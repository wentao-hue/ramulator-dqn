#!/bin/bash
# Reward-EMA parameter fine sweep
# Sweeps reward_beta and reward_ema_gamma for the current DQN reward:
#   r_t = alpha/latency - beta*log1p(EMA(evict)/(EMA(dram_served)+1))
# All other hyperparameters fixed at Phase-1 best values.
#
# Usage: ./run_reward_sweep.sh
# Output: results/reward_sweep_ema/rs_<id>/<workload>.{stats,log}

set -uo pipefail

RAMULATOR="./ramulator"
TRACE_DIR="./cputraces_decompressed"
RESULT_DIR="./results/reward_sweep_ema"
CFG_DIR="./configs/reward_sweep"
TUNE_WL="471.omnetpp"
NCONFIGS=55

NCORES=$(sysctl -n hw.logicalcpu 2>/dev/null || nproc)
MAX_JOBS=$((NCORES > NCONFIGS ? NCONFIGS : NCORES))
echo "Cores: ${NCORES}  max_jobs: ${MAX_JOBS}"

throttle() {
    while [ "$(jobs -rp | wc -l)" -ge "$MAX_JOBS" ]; do
        wait -n 2>/dev/null || sleep 1
    done
}

# ── Build ─────────────────────────────────────────────────────────────────────
if [ ! -f "$RAMULATOR" ]; then
    echo "Building ramulator..."
    if command -v clang++ &>/dev/null; then
        make -j${NCORES} CXX=clang++ ramulator || { echo "Build failed"; exit 1; }
    else
        make -j${NCORES} CXX=g++ ramulator || { echo "Build failed"; exit 1; }
    fi
fi

# ── Generate configs if needed ────────────────────────────────────────────────
if [ ! -d "$CFG_DIR" ] || \
   [ "$(ls ${CFG_DIR}/rs_*.cfg 2>/dev/null | wc -l)" -ne "$NCONFIGS" ] || \
   ! grep -q "reward_ema_gamma" "${CFG_DIR}/manifest.csv" 2>/dev/null; then
    echo "Generating reward sweep configs..."
    python3 gen_reward_sweep_configs.py || { echo "Config gen failed"; exit 1; }
fi

# ── Decompress trace ──────────────────────────────────────────────────────────
mkdir -p "$TRACE_DIR"
[ -f "${TRACE_DIR}/${TUNE_WL}" ] || gunzip -c "cputraces/${TUNE_WL}.gz" > "${TRACE_DIR}/${TUNE_WL}"

# ── Run sweep ─────────────────────────────────────────────────────────────────
echo ""
echo "=== Reward-EMA sweep: β × γ_ema  (${NCONFIGS} experiments) ==="
echo "    $(date)"

total=0; launched=0; skipped=0

for cfg in "${CFG_DIR}"/rs_*.cfg; do
    id=$(basename "$cfg" .cfg)
    outdir="${RESULT_DIR}/${id}"
    mkdir -p "$outdir"
    out="${outdir}/${TUNE_WL}.stats"
    ((total++))

    if [ -f "$out" ] && [ -s "$out" ]; then
        ((skipped++))
        continue
    fi

    echo "  launch ${id}"
    throttle
    (
        "$RAMULATOR" "$cfg" --mode=cpu \
            --stats "$out" \
            "${TRACE_DIR}/${TUNE_WL}" \
            > "${outdir}/${TUNE_WL}.log" 2>&1
        echo "  done  ${id}"
    ) &
    ((launched++))
done

echo "  Summary: total=$total  launched=$launched  skipped=$skipped"
wait
echo "=== Sweep done. $(date) ==="

# ── Quick results check ───────────────────────────────────────────────────────
done_count=$(ls ${RESULT_DIR}/rs_*/${TUNE_WL}.stats 2>/dev/null | wc -l)
echo "Completed: ${done_count}/${NCONFIGS}"
