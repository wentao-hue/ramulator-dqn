# Reward Comparison Results

This branch stores experiment outputs for comparing the previous DQN reward design against the EMA-pressure reward design.

## Directory Layout

- `old-dqn/`: previous DQN reward results from the local run, organized by DRAM size.
- `new-ema/`: EMA-pressure reward results pulled from the server run, organized by DRAM size.
- `baseline-local-old/`: local `dram-first` baseline used to normalize `old-dqn`.
- `baseline-remote-new/`: server `dram-first` baseline used to normalize `new-ema`.
- `summary.csv`: per-size, per-workload raw cycles and normalized slowdown.

## Mean Slowdown vs DRAM-First

| DRAM size | Old DQN reward | New EMA reward | New - Old |
|---|---:|---:|---:|
| 8MB | 1.047x | 1.058x | +0.011x |
| 16MB | 1.173x | 1.055x | -0.117x |
| 32MB | 1.054x | 1.058x | +0.004x |
| 64MB | 1.022x | 1.029x | +0.006x |

Lower is better. Values are normalized to the matching `dram-first` baseline from the same run environment.

## Notes

- The EMA reward uses `R_t = alpha / L_t - beta * log(1 + E_t / (H_t + 1))`.
- The new server run completed all 32 jobs and saved all 32 DQN checkpoints.
- Checkpoint files are included for the EMA run as `*.dqn_weights.bin`.
