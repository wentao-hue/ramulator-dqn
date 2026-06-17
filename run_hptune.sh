#!/bin/bash
# DQN Hyperparameter Tuning — server version
#
# Methodology: Sibyl-style cross-validation with DoE (L81 Taguchi OA)
#   Phase 1 : L81 OA on soplex (81 × 100 ep)
#             → best {lr, γ_disc, batch, buf, reward_alpha, reward_beta, reward_ema_gamma}
#   Phase 2 : Validate best config on 7 workloads
#
#   Tuning workload : 450.soplex  (randomly selected, 1/8)
#   Validation set  : remaining 7 workloads
#   DRAM size       : 32MB
#   Episodes / run  : 100
#   Total runs      : 81 (Phase 1) + 7 (Phase 2)
#
# Usage: ./run_hptune.sh
# Output: results/hptune/{hp_*/,validation/}

set -uo pipefail

RAMULATOR="./ramulator"
TRACE_DIR="./cputraces_decompressed"
RESULT_DIR="./results/hptune"
HPTUNE_CFG_DIR="./configs/hptune"

TUNE_WL="450.soplex"
VALIDATE_WLS=(429.mcf 456.hmmer 462.libquantum 433.milc 471.omnetpp 473.astar 436.cactusADM)

NCORES=$(sysctl -n hw.logicalcpu 2>/dev/null || nproc)
MAX_JOBS=$((NCORES > 81 ? 81 : NCORES))
echo "Cores: ${NCORES}  max_jobs: ${MAX_JOBS}"

throttle() {
    while [ "$(jobs -rp | wc -l)" -ge "$MAX_JOBS" ]; do
        wait -n 2>/dev/null || sleep 1
    done
}

# ── Pre-flight checks ─────────────────────────────────────────────────────────
if [ ! -f "$RAMULATOR" ]; then
    echo "Building ramulator..."
    if command -v clang++ &>/dev/null; then
        make -j${NCORES} CXX=clang++ ramulator || { echo "Build failed"; exit 1; }
    else
        make -j${NCORES} CXX=g++ ramulator || { echo "Build failed"; exit 1; }
    fi
fi

if [ ! -d "$HPTUNE_CFG_DIR" ] || \
   [ "$(ls "${HPTUNE_CFG_DIR}"/hp_*.cfg 2>/dev/null | wc -l)" -lt 81 ] || \
   ! grep -q "reward_ema_gamma" "${HPTUNE_CFG_DIR}/manifest.csv" 2>/dev/null; then
    echo "Generating L81 configs..."
    python3 gen_hptune_configs.py || { echo "Config gen failed"; exit 1; }
fi

# Decompress traces if needed
mkdir -p "$TRACE_DIR"
for wl in "$TUNE_WL" "${VALIDATE_WLS[@]}"; do
    [ -f "${TRACE_DIR}/${wl}" ] || gunzip -c "cputraces/${wl}.gz" > "${TRACE_DIR}/${wl}"
done

# ── Phase 1: Tuning on soplex (L81 OA, 81 × 100 ep) ─────────────────────────
echo ""
echo "=== Phase 1: Tuning on ${TUNE_WL}  (81 × 100 ep) ==="
echo "    $(date)"

total=0; launched=0; skipped=0

for cfg in "${HPTUNE_CFG_DIR}"/hp_*.cfg; do
    id=$(basename "$cfg" .cfg)        # e.g. hp_07
    outdir="${RESULT_DIR}/${id}"
    mkdir -p "$outdir"
    out="${outdir}/${TUNE_WL}.stats"
    ((total++))

    if [ -f "$out" ] && [ -s "$out" ]; then
        echo "  skip ${id}/${TUNE_WL}"
        ((skipped++))
        continue
    fi

    echo "  launch ${id}/${TUNE_WL}"
    throttle
    (
        "$RAMULATOR" "$cfg" --mode=cpu \
            --stats "$out" \
            "${TRACE_DIR}/${TUNE_WL}" \
            > "${outdir}/${TUNE_WL}.log" 2>&1
        echo "  done  ${id}/${TUNE_WL}"
    ) &
    ((launched++))
done

echo "  Phase 1 summary: total=$total launched=$launched skipped=$skipped"
wait
echo "=== Phase 1 done. $(date) ==="

# ── Select best config ─────────────────────────────────────────────────────────
echo ""
echo "=== Selecting best config (Phase 1) by minimum eval cycles ==="
best_id=""
best_cyc=99999999999

for cfg in "${HPTUNE_CFG_DIR}"/hp_*.cfg; do
    id=$(basename "$cfg" .cfg)
    log="${RESULT_DIR}/${id}/${TUNE_WL}.log"
    [ -f "$log" ] || continue
    cyc=$(grep "\[EVAL\]" "$log" | grep -oP "cycles=\K[0-9]+" | tail -1)
    [ -z "$cyc" ] && continue
    printf "  %-10s  eval_cycles=%s\n" "$id" "$cyc"
    if [ "$cyc" -lt "$best_cyc" ]; then
        best_cyc=$cyc
        best_id=$id
    fi
done

if [ -z "$best_id" ]; then
    echo "ERROR: No valid Phase-1 results found."
    exit 1
fi

best_cfg="${HPTUNE_CFG_DIR}/${best_id}.cfg"
echo ""
echo "  *** Best config: ${best_id}  (eval_cycles=${best_cyc}) ***"
grep -E "^lr|^gamma|^batch|^buf|^reward" "$best_cfg"

echo "$best_id" > "${RESULT_DIR}/best_config.txt"
cp "$best_cfg" "${RESULT_DIR}/best_hparams.cfg"

# ── Phase 2: Validate on 7 workloads ─────────────────────────────────────────
echo ""
echo "=== Phase 2: Validation of ${best_id} on 7 workloads ==="
echo "    $(date)"

val_dir="${RESULT_DIR}/validation"
mkdir -p "$val_dir"

for wl in "${VALIDATE_WLS[@]}"; do
    out="${val_dir}/${wl}.stats"
    if [ -f "$out" ] && [ -s "$out" ]; then
        echo "  skip validation/${wl}"
        continue
    fi
    echo "  launch validation/${wl}"
    throttle
    (
        "$RAMULATOR" "$best_cfg" --mode=cpu \
            --stats "$out" \
            "${TRACE_DIR}/${wl}" \
            > "${val_dir}/${wl}.log" 2>&1
        echo "  done  validation/${wl}"
    ) &
done

wait
echo "=== Phase 2 done. $(date) ==="

# ── Final summary ─────────────────────────────────────────────────────────────
echo ""
echo "╔══════════════════════════════════════════════════════════╗"
echo "║  Hyperparameter Tuning Complete (L81, 7 factors)        ║"
echo "╠══════════════════════════════════════════════════════════╣"
printf "  Best config  : %s  (eval_cycles=%s)\n" "$best_id" "$best_cyc"
echo "  Final config : ${RESULT_DIR}/best_hparams.cfg"
echo ""
grep -E "^lr|^gamma|^batch|^buf|^reward" "${RESULT_DIR}/best_hparams.cfg"
echo "╚══════════════════════════════════════════════════════════╝"
echo ""
echo "Next step:"
echo "  python3 analyze_hptune.py       # main-effects plot + Table 2"
echo "  → copy best_hparams.cfg parameters into your main DQN config"
echo "  → re-run full 400-episode DQN experiments"
