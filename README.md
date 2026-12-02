# Deterministic nonogram solver

`main.ts` reads all puzzle instances from `MAKEFUN_INPUT_DIR` (default `/input`) and writes one solution grid per instance under `MAKEFUN_OUTPUT_DIR` (default `/output`). It uses forward/backward line dynamic programming, constraint propagation, damped belief messages, and guided depth-first search. Exact-search budgets are 20,000 line evaluations for grids up to 1,000 cells, 40,000 up to 2,500 cells, and 200,000 for larger grids.

After an exact-search miss, a separate placement optimizer starts from 60 belief sweeps and seeded perturbations. A min-cost line DP projects onto complete legal row placements and then legal column placements of a reflected grid. A continuous state accumulates disagreements, allowing whole runs to move through local optima. All proven cells remain fixed. Agreement between the two placements certifies a solution; otherwise the best row-valid candidate is retained. The fallback runs at most 2,000 sweeps, each containing exactly `height + width` placement DPs. All stopping decisions use work counts; no clock is read. Fixed puzzle ordering and a fixed-seed PRNG make output deterministic. The solver uses only Node standard-library modules and erasable TypeScript syntax.

Practice set (kit, round 34439915), measured December 2, 2026 on this machine with Node v24.22.1: **10/10 solved, score 1,000,000**. Two complete runs took **13.515 s** and **18.016 s** wall time, both below the 25 s target; `diff -r` confirmed byte-identical output. Peak RSS on the second run was 297.9 MiB. The placement fallback solved i009 in 38 sweeps and i010 in 54; the first eight puzzles used exact search, with i008 requiring 105,477 line evaluations. The min-cost placement DP also passed 1,000 small cases against exhaustive enumeration, including proven cells and strided column access.

Per-puzzle wall times below are separate single-puzzle processes, including startup and file I/O (18.343 s summed; distinct from the full-set runs):

| Puzzle | Size | Result | Wall time |
| --- | --- | --- | ---: |
| i001 | 22×17 | Solved | 0.330 s |
| i002 | 23×20 | Solved | 0.324 s |
| i003 | 30×24 | Solved | 0.317 s |
| i004 | 26×21 | Solved | 0.249 s |
| i005 | 44×43 | Solved | 0.680 s |
| i006 | 49×40 | Solved | 0.544 s |
| i007 | 61×66 | Solved | 1.248 s |
| i008 | 60×67 | Solved | 2.716 s |
| i009 | 65×69 | Solved | 6.202 s |
| i010 | 65×68 | Solved | 5.732 s |

Local verification (practice inputs and checker live under uncommitted `.scratch/`):

```sh
time MAKEFUN_INPUT_DIR=.scratch/input MAKEFUN_OUTPUT_DIR=.scratch/out-sol node main.ts
node .scratch/check.mjs .scratch/input .scratch/out-sol
time MAKEFUN_INPUT_DIR=.scratch/input MAKEFUN_OUTPUT_DIR=.scratch/out-sol-repeat node main.ts
diff -r .scratch/out-sol .scratch/out-sol-repeat
```

[![Competition](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![Rank](https://make.fun/badge/nonogram-solver-01-run-20261202/didinska21/nonogram-solver/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![Reward](https://make.fun/badge/nonogram-solver-01-run-20261202/didinska21/nonogram-solver/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
