# Deterministic nonogram solver

`main.ts` reads all puzzle instances from `MAKEFUN_INPUT_DIR` (default `/input`) and writes one solution grid per instance under `MAKEFUN_OUTPUT_DIR` (default `/output`). It uses forward/backward dynamic programming over line states, propagation to a fixpoint, contradiction probing, and depth-first backtracking. Puzzle order and value order are fixed; per-puzzle work is limited by deterministic line-solve-call budgets, with larger budgets for larger grids. Unsolved instances retain the strongest deductions established without an unproven guess.

[![Competition](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![Rank](https://make.fun/badge/nonogram-solver-01-run-20261202/didinska21/nonogram-solver/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![Reward](https://make.fun/badge/nonogram-solver-01-run-20261202/didinska21/nonogram-solver/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
