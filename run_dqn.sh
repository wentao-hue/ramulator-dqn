#!/bin/bash
# Run DQN policy — 4 DRAM sizes × 8 workloads = 32 experiments, 400 episodes each
#
# Hyperparameters baked into configs/HMM-{8,16,32,64}MB.cfg:
#   lr=1e-4  γ=0.9  batch=32  buf=5000  α=10  β=0.05  γ_ema=0.99
#
# Usage:
#   ./run_dqn.sh            # skip already-done experiments
#   ./run_dqn.sh --force    # re-run everything (overwrites existing results)
#
# Output: results/hmm-<size>/dqn/<workload>.{stats,log}

set -uo pipefail

RAMULATOR="./ramulator"
TRACE_DIR="./cputraces"
DECOMP_DIR="./cputraces_decompressed"
RESULT_DIR="./results"
CONFIG_DIR="./configs"

WORKLOADS=(
    429.mcf
    456.hmmer
    462.libquantum
    433.milc
    450.soplex
    471.omnetpp
    473.astar
    436.cactusADM
)

DRAM_SIZES=(8MB 16MB 32MB 64MB)

FORCE=0
[[ "${1:-}" == "--force" ]] && FORCE=1

# 32 jobs total — use all available cores up to 32
NCORES=$(sysctl -n hw.logicalcpu 2>/dev/null || nproc)
MAX_JOBS=$((NCORES > 32 ? 32 : NCORES))
echo "Cores: ${NCORES}  max_jobs: ${MAX_JOBS}  force: ${FORCE}"

throttle() {
    while [ "$(jobs -rp | wc -l)" -ge "$MAX_JOBS" ]; do
        wait -n 2>/dev/null || sleep 1
    done
}

# ── Build ─────────────────────────────────────────────────────────────────────
if [ ! -f "$RAMULATOR" ]; then
    echo "=== Building ramulator ==="
    if command -v clang++ &>/dev/null; then
        make -j${NCORES} CXX=clang++ ramulator || { echo "Build failed"; exit 1; }
    else
        make -j${NCORES} CXX=g++ ramulator || { echo "Build failed"; exit 1; }
    fi
fi

# ── Decompress traces ─────────────────────────────────────────────────────────
echo "=== Decompressing traces (if needed) ==="
mkdir -p "$DECOMP_DIR"
for wl in "${WORKLOADS[@]}"; do
    dest="${DECOMP_DIR}/${wl}"
    if [ -f "$dest" ]; then
        echo "  skip ${wl}"
    else
        src="${TRACE_DIR}/${wl}.gz"
        [ -f "$src" ] || { echo "ERROR: trace not found: $src" >&2; exit 1; }
        echo "  decompressing ${wl} ..."
        gunzip -c "$src" > "$dest"
    fi
done
echo ""

# ── Run DQN ───────────────────────────────────────────────────────────────────
echo "=== Launching DQN experiments (400 episodes each) ==="
echo "    Hyperparameters: lr=1e-4  γ=0.9  batch=32  buf=5000  α=10  β=0.05  γ_ema=0.99"
echo "    $(date)"
echo ""

total=0; skipped=0; launched=0

for size in "${DRAM_SIZES[@]}"; do
    outdir="${RESULT_DIR}/hmm-${size}/dqn"
    mkdir -p "$outdir"
    cfg="${CONFIG_DIR}/HMM-${size}.cfg"

    for wl in "${WORKLOADS[@]}"; do
        out="${outdir}/${wl}.stats"
        ((total++))

        if [ -f "$out" ] && [ -s "$out" ] && [ "$FORCE" -eq 0 ]; then
            echo "  skip  hmm-${size}/dqn/${wl}"
            ((skipped++))
            continue
        fi

        echo "  launch hmm-${size}/dqn/${wl}"
        throttle
        (
            "$RAMULATOR" "$cfg" --mode=cpu \
                --stats "$out" \
                "${DECOMP_DIR}/${wl}" \
                > "${outdir}/${wl}.log" 2>&1
            echo "  done  hmm-${size}/dqn/${wl}"
        ) &
        ((launched++))
    done
done

echo ""
echo "  Summary: total=${total}  launched=${launched}  skipped=${skipped}"
echo ""
echo "=== Waiting for all DQN jobs to finish ==="
echo "    (400 episodes each — this will take a while)"
wait
echo "=== All done. $(date) ==="

# ── Results check ─────────────────────────────────────────────────────────────
echo ""
echo "=== Results check ==="
done_count=$(find "${RESULT_DIR}"/hmm-*/dqn -name "*.stats" 2>/dev/null | wc -l)
echo "  DQN .stats files: ${done_count} / 32"

if [ "$done_count" -ge 32 ]; then
    echo "  All DQN experiments complete!"
    echo ""
    echo "Next step:"
    echo "  python3 plot_results.py    # regenerate figures"
else
    missing=$((32 - done_count))
    echo "  WARNING: ${missing} files missing. Checking logs:"
    for size in "${DRAM_SIZES[@]}"; do
        for wl in "${WORKLOADS[@]}"; do
            out="${RESULT_DIR}/hmm-${size}/dqn/${wl}.stats"
            if [ ! -f "$out" ] || [ ! -s "$out" ]; then
                logf="${RESULT_DIR}/hmm-${size}/dqn/${wl}.log"
                echo "    MISSING: hmm-${size}/dqn/${wl}"
                [ -f "$logf" ] && tail -3 "$logf" | sed 's/^/      /'
            fi
        done
    done
fi
