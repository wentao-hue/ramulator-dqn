#ifndef __HMM_MEMORY_H
#define __HMM_MEMORY_H

/*
 * HMMMemory — Hybrid Main Memory (DRAM + SCM) for the PARL paper.
 *
 * Wraps two independent Controller<DDR4> instances.
 * Page placement decisions are made by PARLAgent (Q-table RL).
 */

#include "Memory.h"
#include "Controller.h"
#include "DDR4.h"
#include "DRAM.h"
#include "PageTable.h"
#include "Config.h"
#include "PARLAgent.h"   // defines PARLState + PARLAgent
#include "DQNAgent.h"    // defines DQNState  + DQNAgent

#include <vector>
#include <functional>
#include <cassert>
#include <cmath>
#include <unordered_map>
#include <climits>

namespace ramulator {

// Delay injected for page faults (memory clock cycles, PARL paper §5.1.2)
static const int PAGE_FAULT_DELAY = 2000;

// 驱逐迁移开销：读 DRAM 页 + 写 SCM 页，约 1000 cycles
static const int MIGRATION_PENALTY_CYCLES = 1000;

// -------------------------------------------------------------------------
class HMMMemory : public MemoryBase {
public:
    
    // ---- Policy --------------------------------------------------------
    enum class Policy {
        PARL,
        DQN,
        DRAM_FIRST,
        RANDOM,
        ROUND_ROBIN
    };
    Policy policy = Policy::PARL;

    // ---- Construction / destruction ------------------------------------

    HMMMemory(Controller<DDR4>* dram_c,
              Controller<DDR4>* scm_c,
              long dram_cap,
              long scm_cap,
              PARLAgent* parl_agent  = nullptr,
              DQNAgent*  dqn_agent   = nullptr)
        : dram_ctrl(dram_c), scm_ctrl(scm_c),
          page_table(dram_cap, scm_cap),
          parl(parl_agent), dqn(dqn_agent)
    {
        init_addr_bits(dram_ctrl->channel->spec, dram_addr_bits, dram_tx_bits);
        init_addr_bits(scm_ctrl->channel->spec,  scm_addr_bits,  scm_tx_bits);
    }

    ~HMMMemory() override {
        delete dram_ctrl;
        delete scm_ctrl;
    }

    // Convenience factory
    static HMMMemory* create(
            const Config&  configs,
            DDR4::Org      dram_org,
            DDR4::Speed    dram_speed,
            DDR4::Org      scm_org,
            DDR4::Speed    scm_speed,
            PARLAgent*     agent = nullptr)
    {
        auto* dram_spec = make_spec(dram_org, dram_speed, 1, 1);
        auto* scm_spec  = make_spec(scm_org,  scm_speed,  1, 1);

        long dram_cap = compute_capacity(dram_spec);
        long scm_cap  = compute_capacity(scm_spec);

        auto* dram_chan = new DRAM<DDR4>(dram_spec, DDR4::Level::Channel);
        auto* scm_chan  = new DRAM<DDR4>(scm_spec,  DDR4::Level::Channel);

        auto* dc = new Controller<DDR4>(configs, dram_chan);
        auto* sc = new Controller<DDR4>(configs, scm_chan);

        return new HMMMemory(dc, sc, dram_cap, scm_cap,
                             agent, nullptr);
    }

    // Factory for DQN policy
    static HMMMemory* create_dqn(
            const Config&  configs,
            DDR4::Org      dram_org,
            DDR4::Speed    dram_speed,
            DDR4::Org      scm_org,
            DDR4::Speed    scm_speed,
            DQNAgent*      agent)
    {
        auto* dram_spec = make_spec(dram_org, dram_speed, 1, 1);
        auto* scm_spec  = make_spec(scm_org,  scm_speed,  1, 1);
        long  dram_cap  = compute_capacity(dram_spec);
        long  scm_cap   = compute_capacity(scm_spec);
        auto* dram_chan  = new DRAM<DDR4>(dram_spec, DDR4::Level::Channel);
        auto* scm_chan   = new DRAM<DDR4>(scm_spec,  DDR4::Level::Channel);
        auto* dc = new Controller<DDR4>(configs, dram_chan);
        auto* sc = new Controller<DDR4>(configs, scm_chan);
        return new HMMMemory(dc, sc, dram_cap, scm_cap, nullptr, agent);
    }

    // ---- MemoryBase interface ------------------------------------------

    double clk_ns() override {
        return dram_ctrl->channel->spec->speed_entry.tCK;
    }

    void tick() override {
        ++num_cycles;
        dram_ctrl->tick();
        scm_ctrl->tick();
    }

    bool send(Request req) override {
        ++total_requests;
        const long vaddr = req.addr;
        const long vpn   = vaddr >> PAGE_SHIFT;

        last_eviction = false;  // 每次新请求重置
        bool is_page_fault = false;
        if (!page_table.exists(vaddr))
            is_page_fault = place_page(req, vaddr);

        // 更新 LRU 时间戳（place_page 之后，设备已确定）
        page_last_access[vpn] = num_cycles;

        const int  dev   = page_table.get_device(vaddr);
        const long paddr = page_table.get_physical(vaddr);

        if (dev == 0)
            translate_addr(paddr, dram_addr_bits, dram_tx_bits, req.addr_vec);
        else
            translate_addr(paddr, scm_addr_bits,  scm_tx_bits,  req.addr_vec);

        wrap_callback(req, vaddr, is_page_fault, last_eviction);

        Controller<DDR4>* ctrl = (dev == 0) ? dram_ctrl : scm_ctrl;
        bool enqueued = ctrl->enqueue(req);
        if (!enqueued) return false;

        if (is_page_fault)
            inject_fault_delay(ctrl, req.addr, req.type);

        if (dev == 0) ++dram_requests; else ++scm_requests;
        return true;
    }

    int pending_requests() override {
        return get_queue_depth(dram_ctrl) + get_queue_depth(scm_ctrl);
    }

    void finish(void) override {
        dram_ctrl->finish(dram_requests, num_cycles);
        scm_ctrl->finish(scm_requests,  num_cycles);
    }

    long page_allocator(long addr, int /*coreid*/) override { return addr; }

    void record_core(int coreid) override {
        dram_ctrl->record_core(coreid);
        scm_ctrl->record_core(coreid);
    }

    void set_high_writeq_watermark(const float wm) override {
        dram_ctrl->set_high_writeq_watermark(wm);
        scm_ctrl->set_high_writeq_watermark(wm);
    }
    void set_low_writeq_watermark(const float wm) override {
        dram_ctrl->set_low_writeq_watermark(wm);
        scm_ctrl->set_low_writeq_watermark(wm);
    }
    void set_bubble_count(long cnt) override { last_bubble_cnt = cnt; }

    // ---- Statistics accessors -----------------------------------------
    long get_total_requests() const { return total_requests; }
    long get_dram_requests()  const { return dram_requests;  }
    long get_scm_requests()   const { return scm_requests;   }
    long get_page_faults()    const { return page_faults;    }
    long get_num_cycles()     const { return num_cycles;     }
    double get_avg_latency()  const {
        return completed_reqs > 0 ? double(total_latency) / completed_reqs : 0.0;
    }
    long get_eviction_count() const { return eviction_count; }

    Controller<DDR4>* dram_controller() const { return dram_ctrl; }
    Controller<DDR4>* scm_controller()  const { return scm_ctrl;  }

    // Public so it can be called from the wrap_callback lambda
    static int get_queue_depth(Controller<DDR4>* c) {
        return c->readq.size() + c->writeq.size() +
               c->otherq.size() + c->actq.size() +
               int(c->pending.size());
    }

    // Reset simulation state between episodes.
    // Clears PageTable, queues, counters — but keeps controllers alive
    // so Stats raw pointers remain valid (avoids segfault on episode 2+).
    void reset() {
        // Reset page table mappings (keeps same capacities)
        page_table.reset();
        rr_counter = 0;

        // Reset counters
        total_requests = dram_requests = scm_requests = 0;
        page_faults = num_cycles = last_bubble_cnt = 0;
        total_latency = completed_reqs = eviction_count = 0;
        last_eviction = false;
        page_last_access.clear();

        // Drain controller queues
        dram_ctrl->readq.q.clear();
        dram_ctrl->writeq.q.clear();
        dram_ctrl->otherq.q.clear();
        dram_ctrl->actq.q.clear();
        dram_ctrl->pending.clear();
        scm_ctrl->readq.q.clear();
        scm_ctrl->writeq.q.clear();
        scm_ctrl->otherq.q.clear();
        scm_ctrl->actq.q.clear();
        scm_ctrl->pending.clear();

        // Reset DRAM node states (Opened rows → Closed, etc.)
        reset_node(dram_ctrl->channel);
        reset_node(scm_ctrl->channel);


        // Reset RowTable: tracks which rows are currently open per bank.
        // Must be cleared to match the DRAM tree (reset to all-Closed above),
        // otherwise episode 2's scheduler sees stale open-row entries → assert.
        dram_ctrl->rowtable->table.clear();
        scm_ctrl->rowtable->table.clear();
        if (parl) parl->pending.clear();
        if (dqn)  dqn->clear_pending();
    }

private:
    // ---- Members -------------------------------------------------------
    Controller<DDR4>* dram_ctrl;
    Controller<DDR4>* scm_ctrl;
    PageTable         page_table;
    PARLAgent*        parl;
    DQNAgent*         dqn;

    std::vector<int> dram_addr_bits, scm_addr_bits;
    int              dram_tx_bits,   scm_tx_bits;

    long last_bubble_cnt = 0;
    long rr_counter      = 0;
    long total_requests  = 0;
    long dram_requests   = 0;
    long scm_requests    = 0;
    long page_faults     = 0;
    long num_cycles      = 0;
    long total_latency   = 0;
    long completed_reqs  = 0;
    long eviction_count  = 0;

    // LRU 追踪：vpn → 最后访问的 cycle（用于挑选驱逐victim）
    std::unordered_map<long, long> page_last_access;
    // 当前请求是否触发了驱逐（传给 reward 函数的 I_evict）
    bool last_eviction   = false;

    // ---- Helpers -------------------------------------------------------

    // Recursively reset DRAM node state (Closed) and row_state map
    static void reset_node(DRAM<DDR4>* node) {
        node->state = node->spec->start[int(node->level)];
        node->row_state.clear();
        for (auto* child : node->children)
            reset_node(child);
    }

    // 找 LRU DRAM 页并驱逐到 SCM，返回是否成功
    bool evict_lru_to_scm() {
        if (!page_table.scm_has_space()) return false;

        long victim_vpn  = -1;
        long oldest_time = LONG_MAX;

        // 遍历所有已映射的 DRAM 页，找最久未访问的
        // （PageTable 内部 table 是 private，通过 get_device 间接查）
        for (auto& [vpn, t] : page_last_access) {
            if (page_table.exists(vpn << PAGE_SHIFT) &&
                page_table.get_device(vpn << PAGE_SHIFT) == 0 &&
                t < oldest_time) {
                oldest_time = t;
                victim_vpn  = vpn;
            }
        }
        if (victim_vpn == -1) return false;

        bool ok = page_table.remap_to_scm(victim_vpn);
        if (ok) {
            ++eviction_count;
            num_cycles += MIGRATION_PENALTY_CYCLES;  // 模拟迁移开销
            last_eviction = true;
        }
        return ok;
    }

    // Build 5D DQNState from live system data
    DQNState observe_dqn(int req_type) const {
        DQNState s;
        s.set(req_type,
              last_bubble_cnt,
              page_table.get_free_dram_pages(),
              page_table.dram_capacity / PAGE_SIZE,
              get_queue_depth(dram_ctrl),
              get_queue_depth(scm_ctrl));
        return s;
    }

    // Build the full 14-bit PARLState from live system data
    PARLState observe(int req_type, bool page_fault) const {
        PARLState s;
        s.req_type   = req_type;
        s.bubble_cnt = last_bubble_cnt;
        s.free_dram  = page_table.get_free_dram_pages();
        s.total_dram = page_table.dram_capacity / PAGE_SIZE;
        s.free_scm   = page_table.get_free_scm_pages();
        s.total_scm  = page_table.scm_capacity  / PAGE_SIZE;
        s.dram_queue = get_queue_depth(dram_ctrl);
        s.scm_queue  = get_queue_depth(scm_ctrl);
        s.page_fault = page_fault;
        return s;
    }

    // Decide device for a new virtual page, map it, return true on page fault.
    // bool place_page(const Request& req, long vaddr) {
    //     PARLState state = observe(int(req.type), false);
    //     int device = parl ? parl->decide(vaddr, state) : 1;  // default: SCM

    //     bool fault = !page_table.dram_has_space() && !page_table.scm_has_space();
    //     if (fault) {
    //         ++page_faults;
    //         device = 1;
    //     } else if (device == 0 && !page_table.dram_has_space()) {
    //         device = 1;
    //     } else if (device == 1 && !page_table.scm_has_space()) {
    //         device = 0;
    //     }

    //     page_table.map(vaddr, device);
    //     return fault;
    // }



    // Decide device for a new virtual page, map it, return true on page fault.
    bool place_page(const Request& req, long vaddr) {
        int device = 0;

        switch (policy) {
            case Policy::DRAM_FIRST:
                device = page_table.dram_has_space() ? 0 : 1;
                break;

            case Policy::RANDOM:
                device = (std::rand() % 2);
                break;

            case Policy::ROUND_ROBIN:
                device = (rr_counter++ % 2);
                break;

            case Policy::PARL:
            default: {
                PARLState state = observe(int(req.type), false);
                device = parl ? parl->decide(vaddr, state) : 1;
                break;
            }

            case Policy::DQN: {
                DQNState state = observe_dqn(int(req.type));
                device = dqn ? dqn->decide(vaddr, state) : 1;
                break;
            }
        }
        // 空间修正：agent 想放 DRAM 但满了 → 先驱逐一个 LRU 页腾出位置
        if (device == 0 && !page_table.dram_has_space()) {
            if (!evict_lru_to_scm()) {
                // 驱逐失败（SCM 也满了）→ 退化到 SCM
                device = 1;
            }
            // 驱逐成功后 DRAM 有空间了，继续放 DRAM
        }

        bool fault = !page_table.dram_has_space() && !page_table.scm_has_space();
        if (fault) {
            ++page_faults;
            device = 1;
        } else if (device == 1 && !page_table.scm_has_space()) {
            device = 0;
        }

        page_table.map(vaddr, device);
        return fault;
    }


    // Wrap req.callback so the active agent's complete() is called on finish.
    void wrap_callback(Request& req, long vaddr, bool fault, bool evicted) {
        struct CBInfo {
            std::function<void(Request&)> orig;
            bool              fault;
            bool              evicted;
            long              vaddr;
            const long*       bubble_cnt;
            PageTable*        pt;
            PARLAgent*        parl;
            DQNAgent*         dqn;
            Controller<DDR4>* dc;
            Controller<DDR4>* sc;
            long*             total_lat;
            long*             completed;
        };
        CBInfo info{req.callback, fault, evicted, vaddr, &last_bubble_cnt,
                    &page_table, parl, dqn, dram_ctrl, scm_ctrl,
                    &total_latency, &completed_reqs};

        req.callback = [info](Request& r) mutable {
            info.orig(r);
            if (r.depart <= 0 || r.arrive <= 0) return;

            long latency = r.depart - r.arrive;
            *info.total_lat += latency;
            ++(*info.completed);

            if (info.parl) {
                // PARL: PARLState next state
                PARLState ns;
                ns.req_type   = int(r.type);
                ns.bubble_cnt = *info.bubble_cnt;
                ns.free_dram  = info.pt->get_free_dram_pages();
                ns.total_dram = info.pt->dram_capacity / PAGE_SIZE;
                ns.free_scm   = info.pt->get_free_scm_pages();
                ns.total_scm  = info.pt->scm_capacity  / PAGE_SIZE;
                ns.dram_queue = HMMMemory::get_queue_depth(info.dc);
                ns.scm_queue  = HMMMemory::get_queue_depth(info.sc);
                ns.page_fault = info.fault;
                info.parl->complete(info.vaddr, latency, info.fault, info.evicted, ns);
            } else if (info.dqn) {
                // DQN: DQNState next state
                DQNState ns;
                ns.set(int(r.type),
                       *info.bubble_cnt,
                       info.pt->get_free_dram_pages(),
                       info.pt->dram_capacity / PAGE_SIZE,
                       HMMMemory::get_queue_depth(info.dc),
                       HMMMemory::get_queue_depth(info.sc));
                bool served_by_dram = (info.pt->get_device(info.vaddr) == 0);
                info.dqn->complete(info.vaddr, latency, info.fault,
                                   info.evicted, served_by_dram, ns);
            }
        };
    }

    // Inject PAGE_FAULT_DELAY into the request that was just enqueued.
    static void inject_fault_delay(Controller<DDR4>* ctrl,
                                   long               vaddr,
                                   Request::Type      type)
    {
        auto try_list = [&](std::list<Request>& q) -> bool {
            for (auto it = q.rbegin(); it != q.rend(); ++it) {
                if (it->addr == vaddr) { it->arrive += PAGE_FAULT_DELAY; return true; }
            }
            return false;
        };
        auto try_deque = [&](std::deque<Request>& q) -> bool {
            for (auto it = q.rbegin(); it != q.rend(); ++it) {
                if (it->addr == vaddr) { it->arrive += PAGE_FAULT_DELAY; return true; }
            }
            return false;
        };

        if (type == Request::Type::READ) {
            if (try_list(ctrl->readq.q))  return;
            try_deque(ctrl->pending);
        } else {
            try_list(ctrl->writeq.q);
        }
    }

    // ---- Address translation (mirrors Memory<DDR4>::send()) -----------

    static void init_addr_bits(DDR4* spec, std::vector<int>& bits, int& tx_bits) {
        const int levels = int(DDR4::Level::MAX);
        bits.resize(levels);
        int* sz = spec->org_entry.count;
        for (int i = 0; i < levels; ++i)
            bits[i] = calc_log2(sz[i]);
        bits[levels - 1] -= calc_log2(spec->prefetch_size);
        tx_bits = calc_log2(spec->prefetch_size * spec->channel_width / 8);
    }

    // RoBaRaCoCh layout (Ramulator default).
    static void translate_addr(long paddr,
                                const std::vector<int>& bits,
                                int tx_bits,
                                std::vector<int>& addr_vec)
    {
        addr_vec.resize(bits.size());
        long addr = paddr;
        clear_lower_bits(addr, tx_bits);
        addr_vec[0]             = slice_lower_bits(addr, bits[0]);
        addr_vec[bits.size()-1] = slice_lower_bits(addr, bits[bits.size()-1]);
        for (int i = 1; i <= int(DDR4::Level::Row); ++i)
            addr_vec[i] = slice_lower_bits(addr, bits[i]);
    }

    // ---- Factory helpers -----------------------------------------------

    static DDR4* make_spec(DDR4::Org org, DDR4::Speed speed, int ch, int rk) {
        auto* s = new DDR4(org, speed);
        s->set_channel_number(ch);
        s->set_rank_number(rk);
        return s;
    }

    static long compute_capacity(DDR4* spec) {
        long cap = spec->channel_width / 8;
        int* sz  = spec->org_entry.count;
        for (int i = 0; i < int(DDR4::Level::MAX); ++i)
            cap *= sz[i];
        return cap;
    }

    // ---- Bit-manipulation utilities ------------------------------------
    static int calc_log2(int val) { int n = 0; while (val >>= 1) ++n; return n; }
    static int slice_lower_bits(long& addr, int bits) {
        if (!bits) return 0;
        int v = addr & ((1 << bits) - 1); addr >>= bits; return v;
    }
    static void clear_lower_bits(long& addr, int bits) { addr >>= bits; }
};

} // namespace ramulator
#endif // __HMM_MEMORY_H