#!/usr/bin/env python3
"""
Analyze DQN hyperparameter tuning results (L81, 7 factors).

Reads:
  results/hptune/hp_*/450.soplex.log     (Phase 1: L81 OA, 81 runs)
  results/hptune/validation/*.log        (Phase 2: cross-validation)

Outputs:
  figures/hptune_maineffects.{pdf,png}   7-panel main-effects plot
  figures/hptune_heatmap.{pdf,png}       reward_alpha × reward_beta heatmap
  Console: best hyperparameter set + Table 2 style summary

Usage: python3 analyze_hptune.py
"""

import os, re, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams

rcParams.update({"font.family":"sans-serif","font.size":9,"pdf.fonttype":42})

RESULTS  = "results/hptune"
FIG_DIR  = "figures"
MANIFEST = "configs/hptune/manifest.csv"
TUNE_WL  = "450.soplex"
MEM_TO_CPU = 8 / 3

os.makedirs(FIG_DIR, exist_ok=True)

# ── Reference: dram-first cycles for soplex at 32MB ──────────────────────────
def ref_dram_first_cycles():
    log = "results/hmm-32MB/dram-first/450.soplex.log"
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
                "lr"             : float(row["lr"]),
                "gamma"          : float(row["gamma"]),
                "batch_size"     : int(row["batch_size"]),
                "buf_cap"        : int(row["buf_cap"]),
                "reward_alpha"   : float(row["reward_alpha"]),
                "reward_beta"    : float(row["reward_beta"]),
                "reward_ema_gamma" : float(row["reward_ema_gamma"]),
            }
except FileNotFoundError:
    print(f"ERROR: manifest not found at {MANIFEST}")
    exit(1)

# ── Parse eval cycles from logs ───────────────────────────────────────────────
def parse_eval_cycles(log_path):
    """Return last [EVAL] cycles= value from log, scaled to CPU cycles."""
    try:
        last = None
        for line in open(log_path):
            m = re.search(r"\[EVAL\].*cycles=(\d+)", line)
            if m: last = float(m.group(1)) * MEM_TO_CPU
        return last
    except FileNotFoundError: pass
    return None

# ── Phase 1 results ───────────────────────────────────────────────────────────
results = {}
for hp_id, hp in manifest.items():
    log = f"{RESULTS}/hp_{hp_id:02d}/{TUNE_WL}.log"
    cyc = parse_eval_cycles(log)
    if cyc is None:
        print(f"  WARNING: no EVAL result for hp_{hp_id:02d}")
        continue
    sd = cyc / ref_cycles if ref_cycles else float("nan")
    results[hp_id] = {"cycles": cyc, "slowdown": sd, **hp}

if not results:
    print("No Phase-1 results found. Run run_hptune.sh first.")
    exit(1)

print(f"\nLoaded {len(results)}/81 Phase-1 tuning results")

# ── Find best ─────────────────────────────────────────────────────────────────
best_id = min(results, key=lambda k: results[k]["slowdown"])
best    = results[best_id]
print(f"\n{'='*65}")
print(f"Best configuration: hp_{best_id:02d}")
print(f"  Slowdown vs dram-first : {best['slowdown']:.4f}")
print(f"  lr                     = {best['lr']:.0e}")
print(f"  γ_discount             = {best['gamma']}")
print(f"  batch_size             = {best['batch_size']}")
print(f"  buf_capacity           = {best['buf_cap']}")
print(f"  reward_alpha (α)       = {best['reward_alpha']:.0f}")
print(f"  reward_beta  (β)       = {best['reward_beta']}")
print(f"  reward_ema_gamma (γ_ema)= {best['reward_ema_gamma']}")
print(f"{'='*65}\n")

# ── 7-panel main-effects plot ─────────────────────────────────────────────────
FACTOR_LABELS = {
    "lr"             : "Learning Rate (lr)",
    "gamma"          : "Discount Factor (γ)",
    "batch_size"     : "Batch Size",
    "buf_cap"        : "Buffer Size",
    "reward_alpha"   : "Latency Coeff. (α)",
    "reward_beta"    : "Eviction-Pressure Weight (β)",
    "reward_ema_gamma": "Reward EMA Decay (γ_ema)",
}

fig_me, axes = plt.subplots(1, 7, figsize=(18, 3.2), sharey=False)
fig_me.suptitle(
    "Hyperparameter Main Effects  (Tuning workload: soplex, 32 MB, L81 DoE)",
    fontsize=10)

for ax, (factor, label) in zip(axes, FACTOR_LABELS.items()):
    levels = sorted(set(r[factor] for r in results.values()))
    means  = []
    for lv in levels:
        subset = [r["slowdown"] for r in results.values() if r[factor] == lv]
        means.append(np.mean(subset))

    ax.plot([str(lv) for lv in levels], means,
            marker="o", color="#D55E00", linewidth=1.8, markersize=7)
    ax.axhline(1.0, color="gray", ls="--", lw=0.8)
    ax.set_title(label, fontsize=8)
    ax.set_xlabel("Level", fontsize=7)
    if ax == axes[0]:
        ax.set_ylabel("Avg Norm. Slowdown\n(vs. DRAM-First)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.grid(axis="y", ls=":", alpha=0.5)

    # Highlight chosen level
    chosen_lv = str(best[factor])
    xticks = [str(lv) for lv in levels]
    if chosen_lv in xticks:
        ci = xticks.index(chosen_lv)
        ax.plot(ci, means[ci], "D", color="blue", markersize=9, zorder=5,
                label="chosen")

fig_me.tight_layout()
for ext in ("pdf", "png"):
    fig_me.savefig(f"{FIG_DIR}/hptune_maineffects.{ext}", bbox_inches="tight", dpi=150)
print(f"Saved hptune_maineffects  (7-panel, 81 runs)")

# ── reward_alpha × reward_beta heatmap ────────────────────────────────────────
alphas = sorted(set(r["reward_alpha"] for r in results.values()))
betas  = sorted(set(r["reward_beta"]  for r in results.values()))

heatmap = np.full((len(betas), len(alphas)), np.nan)
counts  = np.zeros((len(betas), len(alphas)), dtype=int)
for r in results.values():
    ai = alphas.index(r["reward_alpha"])
    bi = betas.index(r["reward_beta"])
    if np.isnan(heatmap[bi, ai]):
        heatmap[bi, ai] = r["slowdown"]
    else:
        heatmap[bi, ai] = (heatmap[bi, ai] * counts[bi, ai] + r["slowdown"]) \
                          / (counts[bi, ai] + 1)
    counts[bi, ai] += 1

fig_hm, ax_hm = plt.subplots(figsize=(5.5, 3.5))
im = ax_hm.imshow(heatmap, aspect="auto", cmap="RdYlGn_r",
                  vmin=np.nanmin(heatmap), vmax=np.nanmax(heatmap))
ax_hm.set_xticks(range(len(alphas)))
ax_hm.set_xticklabels([f"{v:.0f}" for v in alphas])
ax_hm.set_yticks(range(len(betas)))
ax_hm.set_yticklabels([str(b) for b in betas])
ax_hm.set_xlabel("Latency Reward Coeff. (α)")
ax_hm.set_ylabel("NVM-Write Penalty (β)")
ax_hm.set_title("Avg Norm. Slowdown (α × β)  — soplex 32 MB\n"
                "(greener = better; each cell avg over 9 runs)", fontsize=9)
for bi in range(len(betas)):
    for ai in range(len(alphas)):
        v = heatmap[bi, ai]
        if not np.isnan(v):
            ax_hm.text(ai, bi, f"{v:.3f}", ha="center", va="center",
                       fontsize=7.5,
                       color="black" if v < np.nanmedian(heatmap) else "white")
plt.colorbar(im, ax=ax_hm, label="Norm. Slowdown")
fig_hm.tight_layout()
for ext in ("pdf", "png"):
    fig_hm.savefig(f"{FIG_DIR}/hptune_heatmap.{ext}", bbox_inches="tight", dpi=150)
print(f"Saved hptune_heatmap  (α × β, each cell = avg of 9 L81 runs)")

# ── Table 2-style summary (Sibyl format) ──────────────────────────────────────
print("\n╔═══════════════════════════════════════════════════════════════════╗")
print("║  Table: DQN Hyperparameters (Sibyl Table 2 format)               ║")
print("╠══════════════════════════╦═════════════════════╦═════════════════╣")
print("║  Hyper-parameter         ║  Design Space       ║  Chosen Value   ║")
print("╠══════════════════════════╬═════════════════════╬═════════════════╣")
rows = [
    ("Discount factor (γ)",    "0.90 / 0.95 / 0.99",      f"{best['gamma']}"),
    ("Learning rate (lr)",     "1e-4 / 1e-3 / 1e-2",      f"{best['lr']:.0e}"),
    ("Batch size",             "32 / 64 / 128",             f"{best['batch_size']}"),
    ("Buffer capacity",        "1000 / 5000 / 10000",       f"{best['buf_cap']}"),
    ("Latency coeff. (α)",     "10 / 100 / 1000",           f"{best['reward_alpha']:.0f}"),
    ("Evict-pressure β",       "0.0 / 0.05 / 0.10",         f"{best['reward_beta']}"),
    ("Reward EMA γ_ema",       "0.90 / 0.95 / 0.99",        f"{best['reward_ema_gamma']}"),
    ("Target net sync freq.",  "fixed = 100",                "100 (standard DQN)"),
]
for name, space, chosen in rows:
    print(f"║  {name:<24}║  {space:<19}║  {chosen:<15}║")
print("╚══════════════════════════╩═════════════════════╩═════════════════╝")
print(f"\nTuning workload : {TUNE_WL}  (randomly selected, cross-validation)")
print(f"Validation set  : all other 7 workloads")
print(f"DoE design      : L81(3^7), algebraic construction over GF(3)")

# ── Phase 2 validation summary (if available) ────────────────────────────────
val_dir = f"{RESULTS}/validation"
if os.path.isdir(val_dir):
    print(f"\n{'='*65}")
    print(f"Phase-2 Validation Results (best config: hp_{best_id:02d})")
    print(f"{'='*65}")
    val_sds = []
    for wl_log in sorted(os.listdir(val_dir)):
        if not wl_log.endswith(".log"): continue
        wl  = wl_log[:-4]
        cyc = parse_eval_cycles(f"{val_dir}/{wl_log}")
        # Get reference cycles for this workload
        ref_log = f"results/hmm-32MB/dram-first/{wl}.log"
        ref_cyc = None
        try:
            for line in open(ref_log):
                m = re.search(r"ep\d+\s*:.*cycles=(\d+)", line)
                if m: ref_cyc = float(m.group(1)) * MEM_TO_CPU
        except FileNotFoundError: pass
        if cyc and ref_cyc:
            sd = cyc / ref_cyc
            val_sds.append(sd)
            print(f"  {wl:<20}  slowdown = {sd:.4f}")
        else:
            print(f"  {wl:<20}  (missing log)")
    if val_sds:
        print(f"\n  Mean slowdown (7 workloads) : {np.mean(val_sds):.4f}")
        print(f"  Max  slowdown              : {np.max(val_sds):.4f}")
