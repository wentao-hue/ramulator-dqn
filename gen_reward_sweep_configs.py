#!/usr/bin/env python3
"""
Generate reward-EMA parameter fine-sweep configs.

Fix all RL hyperparameters at Phase-1 best values.
Sweep reward_beta and reward_ema_gamma for the current reward:

  r_t = reward_alpha / latency
        - reward_beta * log1p(E_t / (H_t + 1.0))

where E_t and H_t are EMA pressure signals.

Fixed (Phase-1 best):
  lr           = 1e-4
  gamma        = 0.9
  batch_size   = 32
  buf_capacity = 5000
  reward_alpha = 10.0

Swept:
  reward_beta     ∈ {0.00, 0.01, ..., 0.10}  (11 values)
  reward_ema_gamma ∈ {0.90, 0.95, 0.97, 0.99, 0.995}

Total: 11 × 5 = 55 experiments

Output: configs/reward_sweep/rs_<id>.cfg
        configs/reward_sweep/manifest.csv
"""

import os, csv

OUT_DIR = "configs/reward_sweep"
os.makedirs(OUT_DIR, exist_ok=True)

for name in os.listdir(OUT_DIR):
    if name.startswith("rs_") and name.endswith(".cfg"):
        os.remove(os.path.join(OUT_DIR, name))

# ── Fixed hyperparameters (Phase-1 best) ──────────────────────────────────────
FIXED = {
    "lr"           : "1e-4",
    "gamma"        : "0.9",
    "batch_size"   : "32",
    "buf_capacity" : "5000",
    "reward_alpha" : "10.0",
}

# ── Sweep range ────────────────────────────────────────────────────────────────
BETAS      = [round(i * 0.01, 2) for i in range(11)]   # 0.00 ~ 0.10
EMA_GAMMAS = [0.90, 0.95, 0.97, 0.99, 0.995]

# ── Generate configs ──────────────────────────────────────────────────────────
manifest_rows = []
idx = 0

for beta in BETAS:
    for ema_gamma in EMA_GAMMAS:
        cfg_text = f"""\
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

# Fixed (Phase-1 best)
lr           = {FIXED['lr']}
gamma        = {FIXED['gamma']}
batch_size   = {FIXED['batch_size']}
buf_capacity = {FIXED['buf_capacity']}
reward_alpha = {FIXED['reward_alpha']}

# Swept
reward_beta      = {beta}
reward_ema_gamma = {ema_gamma}
"""
        cfg_path = f"{OUT_DIR}/rs_{idx:03d}.cfg"
        with open(cfg_path, "w") as f:
            f.write(cfg_text)

        manifest_rows.append({
            "id"              : idx,
            "reward_beta"     : beta,
            "reward_ema_gamma": ema_gamma,
        })

        print(f"  rs_{idx:03d}: β={beta:.2f}  γ_ema={ema_gamma:.3f}")
        idx += 1

manifest_path = f"{OUT_DIR}/manifest.csv"
with open(manifest_path, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["id", "reward_beta", "reward_ema_gamma"])
    w.writeheader()
    w.writerows(manifest_rows)

print(f"\nGenerated {idx} configs → {OUT_DIR}/")
print(f"Manifest  → {manifest_path}")
print(f"\nFixed: lr={FIXED['lr']}  γ={FIXED['gamma']}  "
      f"batch={FIXED['batch_size']}  buf={FIXED['buf_capacity']}  α={FIXED['reward_alpha']}")
print(f"Swept: β ∈ {BETAS}")
print(f"       γ_ema ∈ {EMA_GAMMAS}")
