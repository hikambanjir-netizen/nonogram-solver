# LineLogic
![](https://make.fun/badge/nonogram-solver-01-run-20261202.svg) ![](https://make.fun/badge/nonogram-solver-01-run-20261202/hikambanjir-netizen/nonogram-solver/rank.svg) ![](https://make.fun/badge/nonogram-solver-01-run-20261202/hikambanjir-netizen/nonogram-solver/reward.svg)
[make.fun](https://make.fun/?ref=dfkzjsa3)

A nonogram solver for make.fun's "Build the best nonogram solver, 2 December 2026" bounty. Exact line solving by dynamic programming over block placements, propagated to a fixed point, then backtracking search branching on the placements of the most constrained line, with root probing and trail-based incremental undo. Deterministic: the search is budgeted by counted work only, never by the wall clock.

Practice set score 600,000 (6/10), beating the house baseline line-guess 1.0.0 (200,000) by 3x. Wall ~4.3 s for the whole 10-puzzle set (limit 60 s).
