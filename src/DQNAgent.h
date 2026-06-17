#ifndef __DQN_AGENT_H
#define __DQN_AGENT_H

/*
 * DQNAgent — Deep Q-Network agent for HMM page placement.
 *
 * Architecture:  5 → FC(64,ReLU) → FC(64,ReLU) → 2
 * Optimizer:     Adam
 * Replay buffer: circular deque, capacity 10000
 * Target net:    synced every 100 train steps
 *
 * State (5D float, RL-APP §3 Table 1):
 *   f[0] type       : 0=read, 1=write
 *   f[1] inst_norm  : bubble_cnt / 1000, capped at 1.0
 *   f[2] cap_dram   : free_dram_pages / total_dram_pages  [0,1]
 *   f[3] queue_dram : dram_queue_depth / 64               [0,1]
 *   f[4] queue_scm  : scm_queue_depth  / 64               [0,1]
 *
 * Actions: 0 = DRAM, 1 = SCM
 *
 * Reward:
 *   R_t = α·(1/L_t) − β·log(1 + E_t/(H_t+δ))
 *   E_t = EMA of per-step DRAM eviction events  (decay = ema_gamma)
 *   H_t = EMA of per-step DRAM-served accesses  (decay = ema_gamma)
 *   δ   = 1.0 (numerical stability)
 */

#include <cmath>
#include <cstring>
#include <cstdio>
#include <deque>
#include <vector>
#include <numeric>
#include <algorithm>
#include <unordered_map>
#include <climits>
#include <random>

namespace ramulator {

// ── State ─────────────────────────────────────────────────────────────────

struct DQNState {
    static const int DIM     = 5;
    static const int MAX_Q   = 64;   // queue depth normaliser

    // Log-scale normaliser for bubble_cnt.
    // Raw bubble_cnt is heavily right-skewed: p50≈10-90, p99≈150-3000+.
    // Linear /1000 compresses 90-99% of values into [0, 0.1], making the
    // feature nearly useless.  log1p maps the typical range [0, 500] to
    // [0, 1] while still distinguishing high-stall from low-stall.
    static constexpr float LOG_BUBBLE_NORM = 6.2146f;  // = log1p(500)

    float f[DIM];

    void set(int req_type, long bubble_cnt,
             long free_dram, long total_dram,
             int  dram_queue, int scm_queue) {
        f[0] = float(req_type);
        f[1] = std::min(std::log1p(float(bubble_cnt)) / LOG_BUBBLE_NORM, 1.0f);
        f[2] = (total_dram > 0) ? float(free_dram) / float(total_dram) : 0.0f;
        f[3] = std::min(float(dram_queue) / float(MAX_Q), 1.0f);
        f[4] = std::min(float(scm_queue)  / float(MAX_Q), 1.0f);
    }
};

// ── DQN Agent ─────────────────────────────────────────────────────────────

class DQNAgent {
public:
    // Network dimensions
    static const int IN  = DQNState::DIM;  // 5
    static const int H1  = 64;
    static const int H2  = 64;
    static const int OUT = 2;

    // ── Hyperparameters (public for external tuning) ──────────────────────
    float lr            = 1e-3f;   // Adam learning rate
    float gamma         = 0.99f;   // discount factor
    float epsilon       = 1.0f;    // initial exploration rate
    float epsilon_decay = 0.01f;   // linear decay per episode
    float beta1         = 0.9f;    // Adam β₁
    float beta2         = 0.999f;  // Adam β₂
    float adam_eps      = 1e-8f;   // Adam numerical stability
    int   batch_size    = 32;
    int   buf_capacity  = 10000;
    int   target_freq   = 100;     // sync target net every N train steps
    int   min_buf_size  = 200;     // start training once buffer reaches this

    // Reward weights
    float reward_alpha    = 100.0f;  // α: latency reward scale (α/L ≈ 1.0 for DRAM)
    float reward_beta     = 0.5f;    // β: eviction-pressure penalty weight
    float reward_ema_gamma = 0.99f;  // EMA decay for E_t and H_t (≈100-step window)

    // ── Statistics ────────────────────────────────────────────────────────
    long total_decisions = 0;
    long dram_decisions  = 0;
    long scm_decisions   = 0;
    long train_steps     = 0;
    int  episodes        = 0;

    // ── Best checkpoint ───────────────────────────────────────────────────
    long  best_cycles  = LONG_MAX;
    int   best_episode = -1;
    bool  has_snapshot = false;

private:
    // ── Main network weights ──────────────────────────────────────────────
    float W1[H1][IN],   b1[H1];
    float W2[H2][H1],   b2[H2];
    float W3[OUT][H2],  b3[OUT];

    // ── Target network weights ────────────────────────────────────────────
    float W1t[H1][IN],  b1t[H1];
    float W2t[H2][H1],  b2t[H2];
    float W3t[OUT][H2], b3t[OUT];

    // ── Adam optimizer states ─────────────────────────────────────────────
    float mW1[H1][IN]={},   vW1[H1][IN]={};   float mb1[H1]={},  vb1[H1]={};
    float mW2[H2][H1]={},   vW2[H2][H1]={};   float mb2[H2]={},  vb2[H2]={};
    float mW3[OUT][H2]={},  vW3[OUT][H2]={};  float mb3[OUT]={}, vb3[OUT]={};
    int   adam_t = 0;

    // ── Replay buffer ─────────────────────────────────────────────────────
    struct Transition {
        float s[IN], s_next[IN];
        int   a;
        float r;
    };
    std::deque<Transition> buffer;

    // ── Pending map: vaddr → (state, action) at decision time ─────────────
    struct PendingEntry { float s[IN]; int a; };
    std::unordered_map<long, PendingEntry> pending;

    // ── Best network snapshot ─────────────────────────────────────────────
    float bW1[H1][IN],  bb1[H1];
    float bW2[H2][H1],  bb2[H2];
    float bW3[OUT][H2], bb3[OUT];

    // ── EMA state for reward pressure signal ─────────────────────────────
    float ema_evict = 0.0f;   // E_t: EMA of eviction events
    float ema_hit   = 0.0f;   // H_t: EMA of DRAM-served accesses

    std::mt19937 rng{42};

public:
    DQNAgent() { init_weights(); copy_to_target(); }

    // ── Epsilon-greedy action selection ───────────────────────────────────
    int decide(long vaddr, const DQNState& s) {
        ++total_decisions;

        int action;
        if (std::uniform_real_distribution<float>(0.f, 1.f)(rng) < epsilon) {
            action = std::uniform_int_distribution<int>(0, OUT - 1)(rng);
        } else {
            float q[OUT];
            forward_inf(s.f, q);
            action = (q[0] >= q[1]) ? 0 : 1;
        }

        PendingEntry e;
        memcpy(e.s, s.f, sizeof(float) * IN);
        e.a = action;
        pending[vaddr] = e;

        if (action == 0) ++dram_decisions; else ++scm_decisions;
        return action;
    }

    // ── Called when a request completes ───────────────────────────────────
    void complete(long vaddr, long latency,
                  bool /*fault*/, bool evicted, bool served_by_dram,
                  const DQNState& next_s) {
        auto it = pending.find(vaddr);
        if (it == pending.end()) return;

        const float* s_t = it->second.s;
        const int    a_t = it->second.a;
        pending.erase(it);

        // Update EMA pressure signals
        ema_evict = reward_ema_gamma * ema_evict + (1.f - reward_ema_gamma) * float(evicted);
        ema_hit   = reward_ema_gamma * ema_hit   + (1.f - reward_ema_gamma) * float(served_by_dram);

        // R_t = α/L_t − β·log(1 + E_t/(H_t+δ))
        float reward = (latency > 0) ? reward_alpha / float(latency) : 0.0f;
        reward -= reward_beta * std::log1p(ema_evict / (ema_hit + 1.0f));

        // Store transition in replay buffer
        Transition t;
        memcpy(t.s,      s_t,      sizeof(float) * IN);
        memcpy(t.s_next, next_s.f, sizeof(float) * IN);
        t.a = a_t;
        t.r = reward;
        if ((int)buffer.size() >= buf_capacity)
            buffer.pop_front();
        buffer.push_back(t);

        // Train whenever buffer is ready
        if ((int)buffer.size() >= min_buf_size)
            train_step();
    }

    // ── End-of-episode housekeeping ───────────────────────────────────────
    void new_episode() {
        ++episodes;
        epsilon = std::max(0.0f, epsilon - epsilon_decay);
        ema_evict = 0.0f;
        ema_hit   = 0.0f;
    }

    void clear_pending() { pending.clear(); }

    float get_epsilon()  const { return epsilon; }
    int   get_episodes() const { return episodes; }

    // ── Best checkpoint ───────────────────────────────────────────────────
    void snapshot(long cycles) {
        memcpy(bW1, W1, sizeof(W1));  memcpy(bb1, b1, sizeof(b1));
        memcpy(bW2, W2, sizeof(W2));  memcpy(bb2, b2, sizeof(b2));
        memcpy(bW3, W3, sizeof(W3));  memcpy(bb3, b3, sizeof(b3));
        best_cycles  = cycles;
        best_episode = episodes;
        has_snapshot = true;
        printf("  [CKPT ep%d] new best cycles=%ld\n", episodes, cycles);
    }

    void restore_best() {
        if (!has_snapshot) return;
        memcpy(W1, bW1, sizeof(W1));  memcpy(b1, bb1, sizeof(b1));
        memcpy(W2, bW2, sizeof(W2));  memcpy(b2, bb2, sizeof(b2));
        memcpy(W3, bW3, sizeof(W3));  memcpy(b3, bb3, sizeof(b3));
        printf("  [CKPT] restored best network from ep%d (cycles=%ld)\n",
               best_episode, best_cycles);
    }

    // ── Persistence ───────────────────────────────────────────────────────
    void save_weights(const char* path) const {
        FILE* f = fopen(path, "wb");
        if (!f) { printf("ERROR: cannot save weights to %s\n", path); return; }
        fwrite(W1, sizeof(W1), 1, f);  fwrite(b1, sizeof(b1), 1, f);
        fwrite(W2, sizeof(W2), 1, f);  fwrite(b2, sizeof(b2), 1, f);
        fwrite(W3, sizeof(W3), 1, f);  fwrite(b3, sizeof(b3), 1, f);
        fclose(f);
        printf("DQN weights saved to %s\n", path);
    }

    bool load_weights(const char* path) {
        FILE* f = fopen(path, "rb");
        if (!f) { printf("INFO: no weights at %s, starting fresh\n", path); return false; }
        fread(W1, sizeof(W1), 1, f);  fread(b1, sizeof(b1), 1, f);
        fread(W2, sizeof(W2), 1, f);  fread(b2, sizeof(b2), 1, f);
        fread(W3, sizeof(W3), 1, f);  fread(b3, sizeof(b3), 1, f);
        fclose(f);
        copy_to_target();
        printf("DQN weights loaded from %s\n", path);
        return true;
    }

    void print_summary() const {
        printf("\n=== DQN Agent Summary ===\n");
        printf("  Episodes        : %d\n",   episodes);
        printf("  Final epsilon   : %.3f\n", epsilon);
        printf("  Train steps     : %ld\n",  train_steps);
        printf("  Total decisions : %ld\n",  total_decisions);
        printf("  DRAM decisions  : %ld\n",  dram_decisions);
        printf("  SCM  decisions  : %ld\n",  scm_decisions);
        printf("  Buffer size     : %zu\n",  buffer.size());
        if (has_snapshot)
            printf("  Best ep/cycles  : %d / %ld\n", best_episode, best_cycles);
    }

private:
    // ── He weight initialisation ──────────────────────────────────────────
    void init_weights() {
        auto he = [&](float* w, int fan_in, int n) {
            float sd = sqrtf(2.0f / float(fan_in));
            std::normal_distribution<float> d(0.0f, sd);
            for (int i = 0; i < n; ++i) w[i] = d(rng);
        };
        he(&W1[0][0], IN,  H1 * IN);
        he(&W2[0][0], H1, H2 * H1);
        he(&W3[0][0], H2, OUT * H2);
        memset(b1, 0, sizeof(b1));
        memset(b2, 0, sizeof(b2));
        memset(b3, 0, sizeof(b3));
    }

    void copy_to_target() {
        memcpy(W1t, W1, sizeof(W1));  memcpy(b1t, b1, sizeof(b1));
        memcpy(W2t, W2, sizeof(W2));  memcpy(b2t, b2, sizeof(b2));
        memcpy(W3t, W3, sizeof(W3));  memcpy(b3t, b3, sizeof(b3));
    }

    // ── Forward pass (inference, no intermediates stored) ─────────────────
    void forward_inf(const float* x, float* q) const {
        float h1[H1], h2[H2];
        for (int j = 0; j < H1; ++j) {
            float s = b1[j];
            for (int i = 0; i < IN; ++i) s += W1[j][i] * x[i];
            h1[j] = s > 0.f ? s : 0.f;
        }
        for (int j = 0; j < H2; ++j) {
            float s = b2[j];
            for (int i = 0; i < H1; ++i) s += W2[j][i] * h1[i];
            h2[j] = s > 0.f ? s : 0.f;
        }
        for (int j = 0; j < OUT; ++j) {
            float s = b3[j];
            for (int i = 0; i < H2; ++i) s += W3[j][i] * h2[i];
            q[j] = s;
        }
    }

    // ── Forward pass storing intermediates (for backprop) ─────────────────
    void forward_train(const float* x, float* q,
                       float* ph1, float* h1,
                       float* ph2, float* h2) const {
        for (int j = 0; j < H1; ++j) {
            float s = b1[j];
            for (int i = 0; i < IN;  ++i) s += W1[j][i] * x[i];
            ph1[j] = s;  h1[j] = s > 0.f ? s : 0.f;
        }
        for (int j = 0; j < H2; ++j) {
            float s = b2[j];
            for (int i = 0; i < H1; ++i) s += W2[j][i] * h1[i];
            ph2[j] = s;  h2[j] = s > 0.f ? s : 0.f;
        }
        for (int j = 0; j < OUT; ++j) {
            float s = b3[j];
            for (int i = 0; i < H2; ++i) s += W3[j][i] * h2[i];
            q[j] = s;
        }
    }

    // ── Target network forward ────────────────────────────────────────────
    void forward_target(const float* x, float* q) const {
        float h1[H1], h2[H2];
        for (int j = 0; j < H1; ++j) {
            float s = b1t[j];
            for (int i = 0; i < IN;  ++i) s += W1t[j][i] * x[i];
            h1[j] = s > 0.f ? s : 0.f;
        }
        for (int j = 0; j < H2; ++j) {
            float s = b2t[j];
            for (int i = 0; i < H1; ++i) s += W2t[j][i] * h1[i];
            h2[j] = s > 0.f ? s : 0.f;
        }
        for (int j = 0; j < OUT; ++j) {
            float s = b3t[j];
            for (int i = 0; i < H2; ++i) s += W3t[j][i] * h2[i];
            q[j] = s;
        }
    }

    // ── Mini-batch training step ──────────────────────────────────────────
    void train_step() {
        int bs = std::min(batch_size, (int)buffer.size());

        // Random batch indices
        std::vector<int> idx(buffer.size());
        std::iota(idx.begin(), idx.end(), 0);
        std::shuffle(idx.begin(), idx.end(), rng);

        // Gradient accumulators (zero-init)
        float dW1[H1][IN]  = {};  float db1[H1]  = {};
        float dW2[H2][H1]  = {};  float db2[H2]  = {};
        float dW3[OUT][H2] = {};  float db3[OUT] = {};

        for (int bi = 0; bi < bs; ++bi) {
            const Transition& tr = buffer[idx[bi]];

            // Forward on main network (stores intermediates)
            float ph1[H1], h1[H1], ph2[H2], h2[H2], q[OUT];
            forward_train(tr.s, q, ph1, h1, ph2, h2);

            // Target Q from frozen target network
            float q_next[OUT];
            forward_target(tr.s_next, q_next);
            float y = tr.r + gamma * std::max(q_next[0], q_next[1]);

            // δ = (Q(s,a) − y) / bs   [averaged over batch]
            float delta = (q[tr.a] - y) / float(bs);

            // ── Layer 3 gradient ──────────────────────────────────────────
            // only output tr.a is non-zero
            for (int i = 0; i < H2; ++i)
                dW3[tr.a][i] += delta * h2[i];
            db3[tr.a] += delta;

            // ── Layer 2 gradient (ReLU) ───────────────────────────────────
            float d_h2[H2] = {};
            for (int i = 0; i < H2; ++i)
                d_h2[i] = delta * W3[tr.a][i];

            for (int i = 0; i < H2; ++i) {
                float dp2 = d_h2[i] * (ph2[i] > 0.f ? 1.f : 0.f);
                for (int j = 0; j < H1; ++j)
                    dW2[i][j] += dp2 * h1[j];
                db2[i] += dp2;
            }

            // ── Layer 1 gradient (ReLU) ───────────────────────────────────
            float d_h1[H1] = {};
            for (int i = 0; i < H2; ++i) {
                float dp2 = d_h2[i] * (ph2[i] > 0.f ? 1.f : 0.f);
                for (int j = 0; j < H1; ++j)
                    d_h1[j] += dp2 * W2[i][j];
            }

            for (int j = 0; j < H1; ++j) {
                float dp1 = d_h1[j] * (ph1[j] > 0.f ? 1.f : 0.f);
                for (int i = 0; i < IN; ++i)
                    dW1[j][i] += dp1 * tr.s[i];
                db1[j] += dp1;
            }
        }

        // ── Adam update ───────────────────────────────────────────────────
        ++adam_t;
        float bc1 = 1.0f - powf(beta1, float(adam_t));
        float bc2 = 1.0f - powf(beta2, float(adam_t));

        auto adam = [&](float* w, float* m, float* v,
                        const float* g, int n) {
            for (int i = 0; i < n; ++i) {
                m[i] = beta1 * m[i] + (1.f - beta1) * g[i];
                v[i] = beta2 * v[i] + (1.f - beta2) * g[i] * g[i];
                w[i] -= lr * (m[i] / bc1) / (sqrtf(v[i] / bc2) + adam_eps);
            }
        };

        adam(&W1[0][0], &mW1[0][0], &vW1[0][0], &dW1[0][0], H1 * IN);
        adam(b1,         mb1,         vb1,         db1,        H1);
        adam(&W2[0][0], &mW2[0][0], &vW2[0][0], &dW2[0][0], H2 * H1);
        adam(b2,         mb2,         vb2,         db2,        H2);
        adam(&W3[0][0], &mW3[0][0], &vW3[0][0], &dW3[0][0], OUT * H2);
        adam(b3,         mb3,         vb3,         db3,        OUT);

        ++train_steps;
        if (train_steps % target_freq == 0)
            copy_to_target();
    }
};

} // namespace ramulator
#endif // __DQN_AGENT_H
