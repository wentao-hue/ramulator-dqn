#include "Processor.h"
#include "Config.h"
#include "Controller.h"
#include "SpeedyController.h"
#include "Memory.h"
#include "DRAM.h"
#include "Statistics.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdlib.h>
#include <functional>
#include <map>

/* Standards */
#include "Gem5Wrapper.h"
#include "DDR3.h"
#include "DDR4.h"
#include "DSARP.h"
#include "GDDR5.h"
#include "LPDDR3.h"
#include "LPDDR4.h"
#include "WideIO.h"
#include "WideIO2.h"
#include "HBM.h"
#include "SALP.h"
#include "ALDRAM.h"
#include "TLDRAM.h"
#include "STTMRAM.h"
#include "PCM.h"

// PARL / DQN
#include "HMMMemory.h"
#include "DQNAgent.h"

using namespace std;
using namespace ramulator;

bool ramulator::warmup_complete = false;

template<typename T>
void run_dramtrace(const Config& configs, Memory<T, Controller>& memory, const char* tracename) {

    /* initialize DRAM trace */
    Trace trace(tracename);

    /* run simulation */
    bool stall = false, end = false;
    int reads = 0, writes = 0, clks = 0;
    long addr = 0;
    Request::Type type = Request::Type::READ;
    map<int, int> latencies;
    auto read_complete = [&latencies](Request& r){latencies[r.depart - r.arrive]++;};

    Request req(addr, type, read_complete);

    while (!end || memory.pending_requests()){
        if (!end && !stall){
            end = !trace.get_dramtrace_request(addr, type);
        }

        if (!end){
            req.addr = addr;
            req.type = type;
            stall = !memory.send(req);
            if (!stall){
                if (type == Request::Type::READ) reads++;
                else if (type == Request::Type::WRITE) writes++;
            }
        }
        else {
            memory.set_high_writeq_watermark(0.0f);
        }

        memory.tick();
        clks ++;
        Stats::curTick++;
    }
    memory.finish();
    Stats::statlist.printall();
}

template <typename T>
void run_cputrace(const Config& configs, Memory<T, Controller>& memory, const std::vector<const char *>& files)
{
    int cpu_tick = configs.get_cpu_tick();
    int mem_tick = configs.get_mem_tick();
    auto send = bind(&Memory<T, Controller>::send, &memory, placeholders::_1);
    Processor proc(configs, files, send, memory);

    long warmup_insts = configs.get_warmup_insts();
    bool is_warming_up = (warmup_insts != 0);

    for(long i = 0; is_warming_up; i++){
        proc.tick();
        Stats::curTick++;
        if (i % cpu_tick == (cpu_tick - 1))
            for (int j = 0; j < mem_tick; j++)
                memory.tick();

        is_warming_up = false;
        for(int c = 0; c < proc.cores.size(); c++){
            if(proc.cores[c]->get_insts() < warmup_insts)
                is_warming_up = true;
        }

        if (is_warming_up && proc.has_reached_limit()) {
            printf("WARNING: The end of the input trace file was reached during warmup. "
                    "Consider changing warmup_insts in the config file. \n");
            break;
        }
    }

    warmup_complete = true;
    printf("Warmup complete! Resetting stats...\n");
    Stats::reset_stats();
    proc.reset_stats();
    assert(proc.get_insts() == 0);

    printf("Starting the simulation...\n");

    int tick_mult = cpu_tick * mem_tick;
    for (long i = 0; ; i++) {
        if (((i % tick_mult) % mem_tick) == 0) {
            proc.tick();
            Stats::curTick++;

            if (configs.calc_weighted_speedup()) {
                if (proc.has_reached_limit()) {
                    break;
                }
            } else {
                if (configs.is_early_exit()) {
                    if (proc.finished())
                    break;
                } else {
                if (proc.finished() && (memory.pending_requests() == 0))
                    break;
                }
            }
        }

        if (((i % tick_mult) % cpu_tick) == 0)
            memory.tick();
    }
    memory.finish();
    Stats::statlist.printall();
}

template<typename T>
void start_run(const Config& configs, T* spec, const vector<const char*>& files) {
  int C = configs.get_channels(), R = configs.get_ranks();
  spec->set_channel_number(C);
  spec->set_rank_number(R);
  std::vector<Controller<T>*> ctrls;
  for (int c = 0 ; c < C ; c++) {
    DRAM<T>* channel = new DRAM<T>(spec, T::Level::Channel);
    channel->id = c;
    channel->regStats("");
    Controller<T>* ctrl = new Controller<T>(configs, channel);
    ctrls.push_back(ctrl);
  }
  Memory<T, Controller> memory(configs, ctrls);

  assert(files.size() != 0);
  if (configs["trace_type"] == "CPU") {
    run_cputrace(configs, memory, files);
  } else if (configs["trace_type"] == "DRAM") {
    run_dramtrace(configs, memory, files[0]);
  }
}


// ---- HMM / PARL functions -----------------------------------------------

void run_hmm_dramtrace(const Config& configs, ramulator::HMMMemory& memory, const char* tracename)
{
    Trace trace(tracename);

    bool stall = false, end = false;
    int reads = 0, writes = 0, clks = 0;
    long addr = 0;
    Request::Type type = Request::Type::READ;
    map<int, int> latencies;
    auto read_complete = [&latencies](Request& r) {
        latencies[r.depart - r.arrive]++;
    };

    Request req(addr, type, read_complete);

    while (!end || memory.pending_requests()) {
        if (!end && !stall)
            end = !trace.get_dramtrace_request(addr, type);

        if (!end) {
            req.addr = addr;
            req.type = type;
            stall = !memory.send(req);
            if (!stall) {
                if (type == Request::Type::READ)  reads++;
                else if (type == Request::Type::WRITE) writes++;
            }
        } else {
            memory.set_high_writeq_watermark(0.0f);
        }

        memory.tick();
        clks++;
        Stats::curTick++;
    }

    memory.finish();

    printf("=== HMM DRAM Simulation Results ===\n");
    printf("  Total requests : %ld\n", memory.get_total_requests());
    printf("  DRAM requests  : %ld\n", memory.get_dram_requests());
    printf("  SCM  requests  : %ld\n", memory.get_scm_requests());
    printf("  Page faults    : %ld\n", memory.get_page_faults());
    printf("  Total cycles   : %ld\n", memory.get_num_cycles());
    printf("  Reads / Writes : %d / %d\n", reads, writes);
    // Stats::statlist.printall() called once in main() after all episodes
}


void run_hmm_cputrace(const Config& configs,
                      ramulator::HMMMemory& memory,
                      const std::vector<const char*>& files)
{
    int cpu_tick = configs.get_cpu_tick();
    int mem_tick = configs.get_mem_tick();

    auto send = bind(&ramulator::HMMMemory::send, &memory, placeholders::_1);
    Processor proc(configs, files, send, memory);

    long warmup_insts = configs.get_warmup_insts();
    bool is_warming_up = (warmup_insts != 0);

    for (long i = 0; is_warming_up; i++) {
        proc.tick();
        Stats::curTick++;
        if (i % cpu_tick == (cpu_tick - 1))
            for (int j = 0; j < mem_tick; j++)
                memory.tick();

        is_warming_up = false;
        for (int c = 0; c < (int)proc.cores.size(); c++)
            if (proc.cores[c]->get_insts() < warmup_insts)
                is_warming_up = true;

        if (is_warming_up && proc.has_reached_limit()) {
            printf("WARNING: trace ended during warmup.\n");
            break;
        }
    }

    warmup_complete = true;
    printf("Warmup complete! Resetting stats...\n");
    Stats::reset_stats();
    proc.reset_stats();

    printf("Starting the simulation...\n");
    int tick_mult = cpu_tick * mem_tick;
    for (long i = 0; ; i++) {
        if (((i % tick_mult) % mem_tick) == 0) {
            proc.tick();
            Stats::curTick++;
            if (configs.calc_weighted_speedup()) {
                if (proc.has_reached_limit()) break;
            } else {
                if (configs.is_early_exit()) {
                    if (proc.finished()) break;
                } else {
                    if (proc.finished() && memory.pending_requests() == 0) break;
                }
            }
        }
        if (((i % tick_mult) % cpu_tick) == 0)
            memory.tick();
    }

    memory.finish();

    printf("=== HMM CPU Simulation Results ===\n");
    printf("  Total requests : %ld\n", memory.get_total_requests());
    printf("  DRAM requests  : %ld\n", memory.get_dram_requests());
    printf("  SCM  requests  : %ld\n", memory.get_scm_requests());
    printf("  Page faults    : %ld\n", memory.get_page_faults());
    printf("  Total cycles   : %ld\n", memory.get_num_cycles());
    // Stats::statlist.printall() called once in main() after all episodes
}


// ---- main ---------------------------------------------------------------

int main(int argc, const char *argv[])
{
    if (argc < 2) {
        printf("Usage: %s <configs-file> --mode=cpu,dram [--stats <filename>] <trace-filename1> <trace-filename2>\n"
            "Example: %s ramulator-configs.cfg --mode=cpu cpu.trace cpu.trace\n", argv[0], argv[0]);
        return 0;
    }

    Config configs(argv[1]);

    const std::string& standard = configs["standard"];
    assert(standard != "" || "DRAM standard should be specified.");

    const char *trace_type = strstr(argv[2], "=");
    trace_type++;
    if (strcmp(trace_type, "cpu") == 0) {
      configs.add("trace_type", "CPU");
    } else if (strcmp(trace_type, "dram") == 0) {
      configs.add("trace_type", "DRAM");
    } else {
      printf("invalid trace type: %s\n", trace_type);
      assert(false);
    }

    int trace_start = 3;
    string stats_out;
    if (strcmp(argv[trace_start], "--stats") == 0) {
      Stats::statlist.output(argv[trace_start+1]);
      stats_out = argv[trace_start+1];
      trace_start += 2;
    } else {
      Stats::statlist.output(standard+".stats");
      stats_out = standard + string(".stats");
    }

    if (strcmp(argv[trace_start], "--mapping") == 0) {
      configs.add("mapping", argv[trace_start+1]);
      trace_start += 2;
    } else {
      configs.add("mapping", "defaultmapping");
    }

    std::vector<const char*> files(&argv[trace_start], &argv[argc]);
    configs.set_core_num(argc - trace_start);

    if (standard == "DDR3") {
      DDR3* ddr3 = new DDR3(configs["org"], configs["speed"]);
      start_run(configs, ddr3, files);
    } else if (standard == "DDR4") {
      DDR4* ddr4 = new DDR4(configs["org"], configs["speed"]);
      start_run(configs, ddr4, files);
    } else if (standard == "SALP-MASA") {
      SALP* salp8 = new SALP(configs["org"], configs["speed"], "SALP-MASA", configs.get_subarrays());
      start_run(configs, salp8, files);
    } else if (standard == "LPDDR3") {
      LPDDR3* lpddr3 = new LPDDR3(configs["org"], configs["speed"]);
      start_run(configs, lpddr3, files);
    } else if (standard == "LPDDR4") {
      LPDDR4* lpddr4 = new LPDDR4(configs["org"], configs["speed"]);
      start_run(configs, lpddr4, files);
    } else if (standard == "GDDR5") {
      GDDR5* gddr5 = new GDDR5(configs["org"], configs["speed"]);
      start_run(configs, gddr5, files);
    } else if (standard == "HBM") {
      HBM* hbm = new HBM(configs["org"], configs["speed"]);
      start_run(configs, hbm, files);
    } else if (standard == "WideIO") {
      WideIO* wio = new WideIO(configs["org"], configs["speed"]);
      start_run(configs, wio, files);
    } else if (standard == "WideIO2") {
      WideIO2* wio2 = new WideIO2(configs["org"], configs["speed"], configs.get_channels());
      wio2->channel_width *= 2;
      start_run(configs, wio2, files);
    } else if (standard == "STTMRAM") {
      STTMRAM* sttmram = new STTMRAM(configs["org"], configs["speed"]);
      start_run(configs, sttmram, files);
    } else if (standard == "PCM") {
      PCM* pcm = new PCM(configs["org"], configs["speed"]);
      start_run(configs, pcm, files);
    } else if (standard == "DSARP") {
      DSARP* dsddr3_dsarp = new DSARP(configs["org"], configs["speed"], DSARP::Type::DSARP, configs.get_subarrays());
      start_run(configs, dsddr3_dsarp, files);
    } else if (standard == "ALDRAM") {
      ALDRAM* aldram = new ALDRAM(configs["org"], configs["speed"]);
      start_run(configs, aldram, files);
    } else if (standard == "TLDRAM") {
      TLDRAM* tldram = new TLDRAM(configs["org"], configs["speed"], configs.get_subarrays());
      start_run(configs, tldram, files);
    } else if (standard == "HMM") {
        string dram_org_str = configs["dram_org"];
        string scm_org_str  = configs["scm_org"];
        if (dram_org_str.empty()) dram_org_str = "DDR4_HMM_16MB";
        if (scm_org_str.empty())  scm_org_str  = "DDR4_HMM_4GB";

        int num_episodes = 1;
        string ep_str = configs["num_episodes"];
        if (!ep_str.empty()) num_episodes = std::stoi(ep_str);

        string policy_str = configs["policy"];
        const bool use_parl = (policy_str == "parl");
        const bool use_dqn  = (policy_str == "dqn");
        const bool use_rl   = use_parl || use_dqn;

        // Baseline policies are deterministic (or don't learn): 1 episode is enough.
        if (!use_rl) num_episodes = 1;

        // Build a per-(workload, DRAM-size) weights filename so parallel instances
        // never share the same file.
        std::string trace_path = files[0];
        size_t slash_pos = trace_path.rfind('/');
        std::string wl_name = (slash_pos == std::string::npos)
                              ? trace_path
                              : trace_path.substr(slash_pos + 1);
        std::string weights_path = (use_dqn ? "dqn_weights_" : "parl_qtable_")
                                 + dram_org_str + "_" + wl_name + ".bin";

        // Create PARL agent if using PARL policy
        ramulator::PARLAgent  parl_agent;
        ramulator::PARLAgent* parl_ptr = nullptr;
        if (use_parl) {
            parl_agent.load_qtable(weights_path.c_str());
            parl_ptr = &parl_agent;
        }

        // Create DQN agent if using DQN policy
        ramulator::DQNAgent  dqn_agent;
        ramulator::DQNAgent* dqn_ptr = nullptr;
        if (use_dqn) {
            // All DQN hyperparameters can be overridden from the config file.
            // This enables the hyperparameter-tuning sweep without recompiling.
            // ── Reward weights ────────────────────────────────────────────────
            if (configs.contains("reward_alpha"))
                dqn_agent.reward_alpha  = std::stof(configs["reward_alpha"]);
            if (configs.contains("reward_beta"))
                dqn_agent.reward_beta   = std::stof(configs["reward_beta"]);
            if (configs.contains("reward_ema_gamma"))
                dqn_agent.reward_ema_gamma = std::stof(configs["reward_ema_gamma"]);
            // ── Training hyperparameters ──────────────────────────────────────
            if (configs.contains("lr"))
                dqn_agent.lr            = std::stof(configs["lr"]);
            if (configs.contains("gamma"))
                dqn_agent.gamma         = std::stof(configs["gamma"]);
            if (configs.contains("batch_size"))
                dqn_agent.batch_size    = std::stoi(configs["batch_size"]);
            if (configs.contains("buf_capacity"))
                dqn_agent.buf_capacity  = std::stoi(configs["buf_capacity"]);
            if (configs.contains("epsilon_decay"))
                dqn_agent.epsilon_decay = std::stof(configs["epsilon_decay"]);
            // ── Print active config ───────────────────────────────────────────
            printf("[DQN] lr=%.0e  γ_disc=%.2f  bs=%d  buf=%d  "
                   "ε_decay=%.4f  α_r=%.1f  β_r=%.2f  γ_ema=%.3f\n",
                   dqn_agent.lr, dqn_agent.gamma,
                   dqn_agent.batch_size, dqn_agent.buf_capacity,
                   dqn_agent.epsilon_decay,
                   dqn_agent.reward_alpha, dqn_agent.reward_beta,
                   dqn_agent.reward_ema_gamma);
            dqn_agent.load_weights(weights_path.c_str());
            dqn_ptr = &dqn_agent;
        }

        assert(files.size() != 0);

        // Create HMMMemory ONCE, reuse via reset() to avoid Stats dangling pointers
        ramulator::HMMMemory* hmm = nullptr;
        if (use_dqn) {
            hmm = ramulator::HMMMemory::create_dqn(
                configs,
                ramulator::DDR4::org_map.at(dram_org_str),
                ramulator::DDR4::Speed::DDR4_HMM_DRAM,
                ramulator::DDR4::org_map.at(scm_org_str),
                ramulator::DDR4::Speed::DDR4_HMM_SCM,
                dqn_ptr);
        } else {
            hmm = ramulator::HMMMemory::create(
                configs,
                ramulator::DDR4::org_map.at(dram_org_str),
                ramulator::DDR4::Speed::DDR4_HMM_DRAM,
                ramulator::DDR4::org_map.at(scm_org_str),
                ramulator::DDR4::Speed::DDR4_HMM_SCM,
                parl_ptr);
        }

        if (policy_str == "dram-first")
            hmm->policy = ramulator::HMMMemory::Policy::DRAM_FIRST;
        else if (policy_str == "random")
            hmm->policy = ramulator::HMMMemory::Policy::RANDOM;
        else if (policy_str == "round-robin")
            hmm->policy = ramulator::HMMMemory::Policy::ROUND_ROBIN;
        else if (policy_str == "dqn")
            hmm->policy = ramulator::HMMMemory::Policy::DQN;
        else
            hmm->policy = ramulator::HMMMemory::Policy::PARL;

        // Processor/Core/Cache stats appended per episode must be purged before
        // the next episode to avoid dangling pointers in reset_stats().
        size_t ep_stats_ckpt = Stats::stats_checkpoint(Stats::statlist);

        const int EVAL_INTERVAL = 10;  // 每隔多少 episode 做一次贪心评估

        for (int ep = 0; ep < num_episodes; ep++) {
            if (ep > 0) {
                Stats::stats_restore(ep_stats_ckpt, Stats::statlist);
                hmm->reset();
            }

            if (use_rl)
                printf("\n=== Episode %d/%d  epsilon=%.3f ===\n",
                       ep + 1, num_episodes,
                       use_parl ? parl_agent.get_epsilon() : dqn_agent.get_epsilon());
            else
                printf("\n=== Episode %d/%d  policy=%s ===\n",
                       ep + 1, num_episodes, policy_str.c_str());

            if (configs["trace_type"] == "CPU")
                run_hmm_cputrace(configs, *hmm, files);
            else
                run_hmm_dramtrace(configs, *hmm, files[0]);

            printf("  ep%-3d: DRAM=%ld  SCM=%ld  faults=%ld  cycles=%ld\n",
                   ep + 1,
                   hmm->get_dram_requests(), hmm->get_scm_requests(),
                   hmm->get_page_faults(),   hmm->get_num_cycles());

            if (use_parl) {
                parl_agent.new_episode();

                // 每 EVAL_INTERVAL 个 episode 做一次贪心评估，记录最优 Q 表
                if ((ep + 1) % EVAL_INTERVAL == 0) {
                    float saved_eps = parl_agent.get_epsilon();
                    parl_agent.epsilon = 0.0f;
                    parl_agent.clear_pending();

                    Stats::stats_restore(ep_stats_ckpt, Stats::statlist);
                    hmm->reset();
                    printf("  [CKPT eval ep%d]\n", ep + 1);
                    if (configs["trace_type"] == "CPU")
                        run_hmm_cputrace(configs, *hmm, files);
                    else
                        run_hmm_dramtrace(configs, *hmm, files[0]);

                    long eval_cycles = hmm->get_num_cycles();
                    if (eval_cycles < parl_agent.best_cycles)
                        parl_agent.snapshot_qtable(eval_cycles);

                    parl_agent.epsilon = saved_eps;
                    parl_agent.clear_pending();
                }
            } else if (use_dqn) {
                dqn_agent.new_episode();

                // 每 EVAL_INTERVAL 个 episode 做一次贪心评估，记录最优网络权重
                if ((ep + 1) % EVAL_INTERVAL == 0) {
                    float saved_eps = dqn_agent.get_epsilon();
                    dqn_agent.epsilon = 0.0f;
                    dqn_agent.clear_pending();

                    Stats::stats_restore(ep_stats_ckpt, Stats::statlist);
                    hmm->reset();
                    printf("  [CKPT eval ep%d]\n", ep + 1);
                    if (configs["trace_type"] == "CPU")
                        run_hmm_cputrace(configs, *hmm, files);
                    else
                        run_hmm_dramtrace(configs, *hmm, files[0]);

                    long eval_cycles = hmm->get_num_cycles();
                    if (eval_cycles < dqn_agent.best_cycles)
                        dqn_agent.snapshot(eval_cycles);

                    dqn_agent.epsilon = saved_eps;
                    dqn_agent.clear_pending();
                }
            }
        }

        // Evaluation with frozen policy — only meaningful for RL agents
        if (use_rl) {
            if (use_parl) {
                parl_agent.restore_best_qtable();
                parl_agent.clear_pending();
                parl_agent.epsilon = 0.0f;
            } else {
                dqn_agent.restore_best();
                dqn_agent.clear_pending();
                dqn_agent.epsilon = 0.0f;
            }

            Stats::stats_restore(ep_stats_ckpt, Stats::statlist);
            hmm->reset();
            printf("\n=== Evaluation (epsilon=0, best checkpoint) ===\n");
            if (configs["trace_type"] == "CPU")
                run_hmm_cputrace(configs, *hmm, files);
            else
                run_hmm_dramtrace(configs, *hmm, files[0]);
            printf("  [EVAL] DRAM=%ld  SCM=%ld  faults=%ld  cycles=%ld  avg_lat=%.2f\n",
                   hmm->get_dram_requests(), hmm->get_scm_requests(),
                   hmm->get_page_faults(),   hmm->get_num_cycles(),
                   hmm->get_avg_latency());
        }

        Stats::stats_restore(ep_stats_ckpt, Stats::statlist);
        printf("DEBUG: before printall\n"); fflush(stdout);
        Stats::statlist.printall();  // ← 必须在 delete hmm 之前
        printf("DEBUG: after printall\n");  fflush(stdout);
        delete hmm;
        printf("DEBUG: after delete\n");    fflush(stdout);

        if (use_parl) {
            parl_agent.print_qtable_summary();
            parl_agent.save_qtable(weights_path.c_str());
            printf("\n=== PARL Agent Final Summary ===\n");
            printf("  Episodes        : %d\n",   parl_agent.get_episodes());
            printf("  Final epsilon   : %.3f\n", parl_agent.get_epsilon());
            printf("  Total decisions : %ld\n",  parl_agent.total_decisions);
            printf("  DRAM decisions  : %ld\n",  parl_agent.dram_decisions);
            printf("  SCM  decisions  : %ld\n",  parl_agent.scm_decisions);
            printf("  Q-updates       : %ld\n",  parl_agent.q_updates);
        } else if (use_dqn) {
            dqn_agent.save_weights(weights_path.c_str());
            dqn_agent.print_summary();
        }
    }

    printf("Simulation done. Statistics written to %s\n", stats_out.c_str());

    return 0;
}