#!/bin/bash
# Run DQN with the current EMA-pressure reward.
#
# This script is intended for server reruns after changing the reward to:
#   r_t = alpha/latency - beta*log1p(EMA(evict)/(EMA(dram_served)+1))
#
# It writes results to a separate policy directory so old DQN results remain
# available for comparison.
#
# Usage:
#   ./run_dqn_ema_reward.sh
#   ./run_dqn_ema_reward.sh --force
#   ./run_dqn_ema_reward.sh --resume-weights
#
# Output:
#   results/hmm-<size>/dqn-ema-reward/<workload>.{stats,log}
#   results/hmm-<size>/dqn-ema-reward/<workload>.dqn_weights.bin

set -uo pipefail

RAMULATOR="./ramulator"
TRACE_DIR="./cputraces"
DECOMP_DIR="./cputraces_decompressed"
RESULT_DIR="./results"
CONFIG_DIR="./configs"
POLICY_DIR="dqn-ema-reward"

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
FRESH_WEIGHTS=1
for arg in "$@"; do
    case "$arg" in
        --force) FORCE=1 ;;
        --resume-weights) FRESH_WEIGHTS=0 ;;
        *)
            echo "Unknown argument: $arg"
            echo "Usage: $0 [--force] [--resume-weights]"
            exit 1
            ;;
    esac
done

NCORES=$(sysctl -n hw.logicalcpu 2>/dev/null || nproc)
MAX_JOBS=$((NCORES > 32 ? 32 : NCORES))
echo "Cores: ${NCORES}  max_jobs: ${MAX_JOBS}  force: ${FORCE}  fresh_weights: ${FRESH_WEIGHTS}"

throttle() {
    while [ "$(jobs -rp | wc -l)" -ge "$MAX_JOBS" ]; do
        wait -n 2>/dev/null || sleep 1
    done
}

get_dram_org() {
    awk -F= '/^[[:space:]]*dram_org[[:space:]]*=/ {
        gsub(/[[:space:]]/, "", $2);
        print $2;
        exit;
    }' "$1"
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

echo "=== Launching DQN EMA-reward experiments ==="
echo "    The program evaluates every 10 episodes and restores the best checkpoint for final [EVAL]."
echo "    Config reward fields are read from configs/HMM-{8,16,32,64}MB.cfg."
echo "    $(date)"
echo ""

total=0; skipped=0; launched=0

for size in "${DRAM_SIZES[@]}"; do
    cfg="${CONFIG_DIR}/HMM-${size}.cfg"
    dram_org=$(get_dram_org "$cfg")
    if [ -z "$dram_org" ]; then
        echo "ERROR: cannot find dram_org in $cfg"
        exit 1
    fi

    outdir="${RESULT_DIR}/hmm-${size}/${POLICY_DIR}"
    mkdir -p "$outdir"

    for wl in "${WORKLOADS[@]}"; do
        out="${outdir}/${wl}.stats"
        log="${outdir}/${wl}.log"
        weight="dqn_weights_${dram_org}_${wl}.bin"
        saved_weight="${outdir}/${wl}.dqn_weights.bin"
        ((total++))

        if [ -f "$out" ] && [ -s "$out" ] && [ "$FORCE" -eq 0 ]; then
            echo "  skip  hmm-${size}/${POLICY_DIR}/${wl}"
            ((skipped++))
            continue
        fi

        if [ "$FRESH_WEIGHTS" -eq 1 ]; then
            rm -f "$weight"
        fi

        echo "  launch hmm-${size}/${POLICY_DIR}/${wl}"
        throttle
        (
            "$RAMULATOR" "$cfg" --mode=cpu \
                --stats "$out" \
                "${DECOMP_DIR}/${wl}" \
                > "$log" 2>&1
            status=$?
            if [ -f "$weight" ]; then
                cp "$weight" "$saved_weight"
            fi
            if [ "$status" -eq 0 ]; then
                echo "  done  hmm-${size}/${POLICY_DIR}/${wl}"
            else
                echo "  FAIL  hmm-${size}/${POLICY_DIR}/${wl} status=${status}"
            fi
            exit "$status"
        ) &
        ((launched++))
    done
done

echo ""
echo "  Summary: total=${total}  launched=${launched}  skipped=${skipped}"
echo ""
echo "=== Waiting for all DQN EMA-reward jobs to finish ==="
wait
echo "=== All done. $(date) ==="

echo ""
echo "=== Results check ==="
done_count=$(find "${RESULT_DIR}"/hmm-*/"${POLICY_DIR}" -name "*.stats" -size +0c 2>/dev/null | wc -l | tr -d ' ')
ckpt_count=$(find "${RESULT_DIR}"/hmm-*/"${POLICY_DIR}" -name "*.dqn_weights.bin" -size +0c 2>/dev/null | wc -l | tr -d ' ')
echo "  DQN EMA-reward .stats files : ${done_count} / 32"
echo "  Saved DQN checkpoints       : ${ckpt_count} / 32"

if [ "$done_count" -lt 32 ]; then
    echo "  Missing jobs:"
    for size in "${DRAM_SIZES[@]}"; do
        for wl in "${WORKLOADS[@]}"; do
            out="${RESULT_DIR}/hmm-${size}/${POLICY_DIR}/${wl}.stats"
            if [ ! -f "$out" ] || [ ! -s "$out" ]; then
                logf="${RESULT_DIR}/hmm-${size}/${POLICY_DIR}/${wl}.log"
                echo "    MISSING: hmm-${size}/${POLICY_DIR}/${wl}"
                [ -f "$logf" ] && tail -3 "$logf" | sed 's/^/      /'
            fi
        done
    done
fi
