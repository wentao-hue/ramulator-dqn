#!/bin/bash
# Hyperparameter sensitivity sweep for the DQN reward-EMA function
#
# Sweeps β (eviction-pressure weight) and γ_ema (EMA decay) at α=10 (fixed).
# Runs all 8 SPEC CPU2006 workloads at 32MB DRAM, 100 episodes each.
#
# Output: results/sensitivity_ema/b{BETA}_ge{EMA}/<workload>.{stats,log}
# Usage : ./run_sensitivity.sh
#
# Estimated runtime: ~30-50 min on 8-core Mac (64 parallel instances max)

set -uo pipefail

RAMULATOR="./ramulator"
TRACE_DIR="./cputraces_decompressed"
RESULT_DIR="./results/sensitivity_ema"
CONFIG_DIR="./configs"
DRAM_SIZE="32MB"
SENS_EPISODES=100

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

# α is fixed (α/L_DRAM ≈ 1.0 is physically calibrated)
ALPHA=10

# β: eviction-pressure penalty weight
BETAS=(0.00 0.05 0.10)

# γ_ema: EMA decay for recent eviction/DRAM-service pressure
EMA_GAMMAS=(0.90 0.95 0.99)

NCORES=$(sysctl -n hw.logicalcpu 2>/dev/null || nproc)
MAX_JOBS=$((NCORES > 32 ? 32 : NCORES))
echo "CPU cores: ${NCORES}, max parallel jobs: ${MAX_JOBS}"

throttle() {
    while [ "$(jobs -rp | wc -l)" -ge "$MAX_JOBS" ]; do
        wait -n 2>/dev/null || sleep 1
    done
}

# ── Build check ────────────────────────────────────────────────────────────────
if [ ! -f "$RAMULATOR" ]; then
    echo "=== Building ramulator ==="
    make -j${NCORES} ramulator || { echo "Build failed"; exit 1; }
fi

# ── Trace check ────────────────────────────────────────────────────────────────
for wl in "${WORKLOADS[@]}"; do
    if [ ! -f "${TRACE_DIR}/${wl}" ]; then
        echo "Decompressing ${wl}..."
        gunzip -c "cputraces/${wl}.gz" > "${TRACE_DIR}/${wl}" || exit 1
    fi
done

# ── Sweep ──────────────────────────────────────────────────────────────────────
total=0; launched=0; skipped=0

echo ""
echo "=== Starting sensitivity sweep: α=${ALPHA}, β∈(${BETAS[*]}), γ_ema∈(${EMA_GAMMAS[*]}) ==="
echo "    $(date)"
echo ""

for beta in "${BETAS[@]}"; do
    for ema_gamma in "${EMA_GAMMAS[@]}"; do
        tag="b${beta}_ge${ema_gamma}"
        outdir="${RESULT_DIR}/${tag}"
        mkdir -p "$outdir"

        for wl in "${WORKLOADS[@]}"; do
            out="${outdir}/${wl}.stats"
            ((total++))

            if [ -f "$out" ] && [ -s "$out" ]; then
                echo "  skip ${tag}/${wl}"
                ((skipped++))
                continue
            fi

            echo "  launch ${tag}/${wl}"

            # Inject hyperparameters into a temporary config
            # We patch: policy=dqn, num_episodes, and the reward-EMA weights
            # via sed into the config file, then pass extra --reward-* flags if
            # supported — here we embed them as config keys that DQNAgent reads.
            tmpconf=$(mktemp /tmp/sens_XXXXXX)
            sed -e "s/^policy=.*/policy=dqn/" \
                -e "s/^num_episodes=.*/num_episodes=${SENS_EPISODES}/" \
                "${CONFIG_DIR}/HMM-${DRAM_SIZE}.cfg" > "$tmpconf"
            # Append reward weights as extra config entries
            printf "\nreward_alpha=%s\nreward_beta=%s\nreward_ema_gamma=%s\n" \
                   "$ALPHA" "$beta" "$ema_gamma" >> "$tmpconf"

            throttle
            (
                $RAMULATOR "$tmpconf" --mode=cpu \
                    --stats "$out" \
                    "${TRACE_DIR}/${wl}" \
                    > "${outdir}/${wl}.log" 2>&1
                rm -f "$tmpconf"
                echo "  done  ${tag}/${wl}"
            ) &
            ((launched++))
        done
    done
done

echo ""
echo "=== Summary: total=$total  launched=$launched  skipped=$skipped ==="
echo "=== Waiting for all jobs... ==="
wait
echo "=== Sweep done. $(date) ==="

# ── Quick result check ─────────────────────────────────────────────────────────
echo ""
echo "=== Results check ==="
for beta in "${BETAS[@]}"; do
    for ema_gamma in "${EMA_GAMMAS[@]}"; do
        tag="b${beta}_ge${ema_gamma}"
        n=$(find "${RESULT_DIR}/${tag}" -name "*.stats" -size +0c 2>/dev/null | wc -l | tr -d ' ')
        echo "  ${tag}: ${n}/8"
    done
done
