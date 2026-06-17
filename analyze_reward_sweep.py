#!/usr/bin/env python3
"""
Analyze reward-EMA parameter fine-sweep results.

Reads: results/reward_sweep_ema/rs_*/471.omnetpp.log
Outputs:
  figures/reward_sweep_heatmap.{pdf,png}   β × γ_ema heatmap of slowdown
  Console: best (β, γ_ema) combination

Usage: python3 analyze_reward_sweep.py
"""

import os, re, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams

rcParams.update({"font.family":"sans-serif","font.size":9,"pdf.fonttype":42})

RESULTS  = "results/reward_sweep_ema"
FIG_DIR  = "figures"
MANIFEST = "configs/reward_sweep/manifest.csv"
TUNE_WL  = "471.omnetpp"
MEM_TO_CPU = 8 / 3

os.makedirs(FIG_DIR, exist_ok=True)

# ── Reference cycles ──────────────────────────────────────────────────────────
def ref_dram_first_cycles():
    log = "results/hmm-32MB/dram-first/471.omnetpp.log"
    try:
        for line in open(log):
            m = re.search(r"ep\d+\s*:.*cycles=(\d+)", line)
            if m: return float(m.group(1)) * MEM_TO_CPU
    except FileNotFoundError: pass
    return None

ref_cycles = ref_dram_first_cycles()
print(f"Reference (dram-first 32MB soplex): {ref_cycles:.0f} CPU cycles" if ref_cycles
      else "WARNING: dram-first reference not found")

# ── Load manifest ─────────────────────────────────────────────────────────────
manifest = {}
try:
    with open(MANIFEST) as f:
        for row in csv.DictReader(f):
            manifest[int(row["id"])] = {
                "reward_beta"     : float(row["reward_beta"]),
                "reward_ema_gamma": float(row["reward_ema_gamma"]),
            }
except FileNotFoundError:
    print(f"ERROR: manifest not found at {MANIFEST}")
    exit(1)

# ── Parse eval cycles ─────────────────────────────────────────────────────────
def parse_eval_cycles(log_path):
    try:
        last = None
        for line in open(log_path):
            m = re.search(r"\[EVAL\].*cycles=(\d+)", line)
            if m: last = float(m.group(1)) * MEM_TO_CPU
        return last
    except FileNotFoundError: pass
    return None

# ── Load results ──────────────────────────────────────────────────────────────
results = {}
for hp_id, hp in manifest.items():
    log = f"{RESULTS}/rs_{hp_id:03d}/{TUNE_WL}.log"
    cyc = parse_eval_cycles(log)
    if cyc is None:
        continue
    sd = cyc / ref_cycles if ref_cycles else float("nan")
    results[hp_id] = {"slowdown": sd, **hp}

print(f"Loaded {len(results)}/{len(manifest)} results")
if not results:
    print("No results found. Run run_reward_sweep.sh first.")
    exit(1)

# ── Find best ─────────────────────────────────────────────────────────────────
best_id = min(results, key=lambda k: results[k]["slowdown"])
best    = results[best_id]
print(f"\nBest: β={best['reward_beta']:.2f}  γ_ema={best['reward_ema_gamma']:.3f}"
      f"  slowdown={best['slowdown']:.4f}")

# ── Build heatmap ─────────────────────────────────────────────────────────────
betas      = sorted(set(r["reward_beta"]      for r in results.values()))
ema_gammas = sorted(set(r["reward_ema_gamma"] for r in results.values()))

heatmap = np.full((len(betas), len(ema_gammas)), np.nan)
for r in results.values():
    bi = betas.index(r["reward_beta"])
    gi = ema_gammas.index(r["reward_ema_gamma"])
    heatmap[bi, gi] = r["slowdown"]

# ── Plot ──────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 7))

im = ax.imshow(heatmap, aspect="auto", cmap="RdYlGn_r",
               vmin=np.nanmin(heatmap), vmax=np.nanmax(heatmap))

ax.set_xticks(range(len(ema_gammas)))
ax.set_xticklabels([f"{g:.3f}" for g in ema_gammas], fontsize=7, rotation=45)
ax.set_yticks(range(len(betas)))
ax.set_yticklabels([f"{b:.2f}" for b in betas], fontsize=7)
ax.set_xlabel("Reward EMA Decay (γ_ema)", fontsize=9)
ax.set_ylabel("Eviction-Pressure Weight (β)", fontsize=9)
ax.set_title("Norm. Slowdown vs DRAM-First  (β × γ_ema fine sweep)\n"
             "soplex 32MB  |  fixed: lr=1e-4  γ=0.9  batch=32  buf=5000  α=10\n"
             "(greener = better)", fontsize=9)

# Cell annotations
for bi in range(len(betas)):
    for gi in range(len(ema_gammas)):
        v = heatmap[bi, gi]
        if not np.isnan(v):
            ax.text(gi, bi, f"{v:.3f}", ha="center", va="center",
                    fontsize=5.5,
                    color="black" if v < np.nanmedian(heatmap) else "white")

# Mark best cell
best_bi = betas.index(best["reward_beta"])
best_gi = ema_gammas.index(best["reward_ema_gamma"])
ax.add_patch(plt.Rectangle((best_gi - 0.5, best_bi - 0.5), 1, 1,
                            fill=False, edgecolor="blue", lw=2.5))

plt.colorbar(im, ax=ax, label="Norm. Slowdown")
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(f"{FIG_DIR}/reward_sweep_heatmap.{ext}", bbox_inches="tight", dpi=150)
print(f"Saved figures/reward_sweep_heatmap")

# ── Summary ───────────────────────────────────────────────────────────────────
print(f"\n{'='*55}")
print(f"Reward Fine Sweep Result (soplex 32MB)")
print(f"{'='*55}")
print(f"  reward_beta      (β)    = {best['reward_beta']:.2f}")
print(f"  reward_ema_gamma (γ_ema)= {best['reward_ema_gamma']:.3f}")
print(f"  Slowdown            = {best['slowdown']:.4f}")
print(f"  (β=0, first γ_ema level baseline: "
      f"{results[0]['slowdown']:.4f})" if 0 in results else "")
print(f"{'='*55}")
print(f"\nFinal hyperparameters:")
print(f"  lr=1e-4  γ=0.9  batch=32  buf=5000  α=10")
print(f"  β={best['reward_beta']:.2f}  γ_ema={best['reward_ema_gamma']:.3f}")
