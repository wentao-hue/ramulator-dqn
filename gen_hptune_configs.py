#!/usr/bin/env python3
"""
Generate hyperparameter tuning configurations for DQN using
Design of Experiments (DoE) — L81(3^7) Taguchi orthogonal array.

Hyper-parameters tuned (7 factors, 3 levels each):
  lr            : Adam learning rate           {1e-4, 1e-3, 1e-2}
  gamma         : discount factor              {0.90, 0.95, 0.99}
  batch_size    : replay batch size            {32, 64, 128}
  buf_cap       : experience buffer capacity   {1000, 5000, 10000}
  reward_alpha  : latency reward coefficient   {10, 100, 1000}
  reward_beta   : eviction-pressure weight     {0.0, 0.05, 0.10}
  reward_ema_gamma: EMA decay for pressure      {0.90, 0.95, 0.99}

Reward function:
  r_t = reward_alpha / latency
        - reward_beta * log1p(E_t / (H_t + 1.0))

Fixed (not tuned):
  reward_alpha is NO LONGER fixed — it is tuned above.
  beta1/beta2/adam_eps = standard Adam values
  target_freq  = 100  (standard DQN target network sync period)
  num_episodes = 100

L81 construction:
  81 runs = 3^4 full factorial on base variables (a, b, c, d).
  7 columns derived algebraically over GF(3):
    col[0] = a
    col[1] = b
    col[2] = c
    col[3] = d
    col[4] = (a +  b) mod 3
    col[5] = (a + 2b) mod 3
    col[6] = (b +  c) mod 3
  Each pair of columns has all 9 level-combinations appearing exactly 9 times
  → valid strength-2 OA, main effects estimable without confounding.

Cross-validation strategy (following Sibyl §5):
  Tuning workload  : 450.soplex  (randomly selected)
  Validation set   : remaining 7 workloads

Output: configs/hptune/hp_<id>.cfg  (81 configs, zero-padded to 2 digits)
        configs/hptune/manifest.csv  (id → hyperparameter mapping)
"""

import os, csv, itertools

OUT_DIR = "configs/hptune"
os.makedirs(OUT_DIR, exist_ok=True)

# ── Design space (3 levels each, 7 factors) ────────────────────────────────────
LEVELS = {
    "lr"             : [1e-4,  1e-3,  1e-2],
    "gamma"          : [0.90,  0.95,  0.99],
    "batch_size"     : [32,    64,    128],
    "buf_cap"        : [1000,  5000,  10000],
    "reward_alpha"   : [10.0,  100.0, 1000.0],
    "reward_beta"    : [0.00,  0.05,  0.10],
    "reward_ema_gamma": [0.90, 0.95,  0.99],
}

FACTORS = list(LEVELS.keys())   # fixed order → matches OA column order

# ── L81 algebraic construction over GF(3) ─────────────────────────────────────
# Base: 4 independent variables (a, b, c, d) ∈ {0,1,2}^4 → 81 rows
# Derived columns are linear combinations mod 3.
# Column assignment (index → factor):
#   0:a → lr          3:d    → buf_cap
#   1:b → gamma       4:a+b  → reward_alpha
#   2:c → batch_size  5:a+2b → reward_beta
#                     6:b+c  → reward_ema_gamma

def build_L81():
    rows = []
    for a, b, c, d in itertools.product(range(3), repeat=4):
        rows.append([
            a,
            b,
            c,
            d,
            (a +   b) % 3,
            (a + 2*b) % 3,
            (b +   c) % 3,
        ])
    assert len(rows) == 81
    return rows

def verify_oa(rows, ncols):
    """Verify that every pair of columns is balanced (OA strength 2)."""
    for i in range(ncols):
        for j in range(i + 1, ncols):
            counts = {}
            for row in rows:
                key = (row[i], row[j])
                counts[key] = counts.get(key, 0) + 1
            assert len(counts) == 9, \
                f"  OA FAIL: columns ({i},{j}) — only {len(counts)}/9 pairs present"
            assert all(v == 9 for v in counts.values()), \
                f"  OA FAIL: columns ({i},{j}) — unequal counts: {counts}"
    print("  OA strength-2 verified: all column pairs balanced (9 × 9 = 81 ✓)")

L81 = build_L81()
verify_oa(L81, len(FACTORS))

# ── Generate configs & manifest ───────────────────────────────────────────────
manifest_rows = []

for i, oa_row in enumerate(L81):
    hp = {FACTORS[j]: LEVELS[FACTORS[j]][oa_row[j]] for j in range(len(FACTORS))}

    cfg_text  = f"""\
standard = HMM
channels = 1
ranks = 1

dram_org = DDR4_HMM_32MB
scm_org = DDR4_HMM_4GB

record_cmd_trace = off
print_cmd_trace = off

cpu_tick = 8
mem_tick = 3
early_exit = on
expected_limit_insts = 200000000
warmup_insts = 0
cache = no
translation = None

policy = dqn
num_episodes = 100

# Tuned hyperparameters (L81 run {i:02d})
reward_alpha   = {hp['reward_alpha']:.1f}
reward_beta    = {hp['reward_beta']}
reward_ema_gamma = {hp['reward_ema_gamma']}
lr             = {hp['lr']:.0e}
gamma          = {hp['gamma']}
batch_size     = {int(hp['batch_size'])}
buf_capacity   = {int(hp['buf_cap'])}
"""

    cfg_path = f"{OUT_DIR}/hp_{i:02d}.cfg"
    with open(cfg_path, "w") as f:
        f.write(cfg_text)

    manifest_rows.append({
        "id"            : i,
        "lr"            : hp["lr"],
        "gamma"         : hp["gamma"],
        "batch_size"    : int(hp["batch_size"]),
        "buf_cap"       : int(hp["buf_cap"]),
        "reward_alpha"  : hp["reward_alpha"],
        "reward_beta"   : hp["reward_beta"],
        "reward_ema_gamma": hp["reward_ema_gamma"],
    })

    print(f"  hp_{i:02d}: lr={hp['lr']:.0e}  γ={hp['gamma']}  "
          f"bs={int(hp['batch_size'])}  buf={int(hp['buf_cap'])}  "
          f"α={hp['reward_alpha']:.0f}  β={hp['reward_beta']}  "
          f"γ_ema={hp['reward_ema_gamma']}")

manifest_path = f"{OUT_DIR}/manifest.csv"
with open(manifest_path, "w", newline="") as f:
    fieldnames = ["id","lr","gamma","batch_size","buf_cap",
                  "reward_alpha","reward_beta","reward_ema_gamma"]
    w = csv.DictWriter(f, fieldnames=fieldnames)
    w.writeheader()
    w.writerows(manifest_rows)

print(f"\nGenerated {len(L81)} configs → {OUT_DIR}/")
print(f"Manifest  → {manifest_path}")
print(f"\nCross-validation setup (Sibyl-style):")
print(f"  Tuning workload  : 450.soplex  (1/8 randomly selected)")
print(f"  Validation set   : 429.mcf 456.hmmer 462.libquantum 433.milc")
print(f"                     471.omnetpp 473.astar 436.cactusADM")
print(f"  DRAM size        : 32MB")
print(f"  Episodes / run   : 100")
print(f"  Total runs       : 81  (L81 orthogonal array)")
print(f"\nDesign: 7 factors × 3 levels, L81(3^7) via GF(3) algebraic construction")
