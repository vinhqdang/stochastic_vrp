# Analysis plan, fixed before any call on the evaluation data

Committed before the first evaluation call; the git history gives the time.
Settings, arms and data: `EXPERIMENT_SPEC.md`. Evaluation instances have not
been used in any earlier experiment of this paper with an LLM or a scorer.

Main model: `gemma-4-31b-it` (temperature 0).
Second model if quota allows: `gemini-3.5-flash-lite`.

**Primary arm: `pr_ce_k2`.** k = 2 is chosen now from earlier data. Other k are
secondary and reported whatever they show.

Primary comparisons, accuracy difference on paired instances:

| | Setting | Comparison | Question |
|---|---|---|---|
| H1 | indep | pr_ce_k2 vs shared_ce_k3 | superiority, two-sided |
| H2 | indep | pr_ce_k2 vs broadcast | non-inferiority, margin 5 points (lower 95% limit > -5) |
| H3 | indep | pr_ce_k2 vs rcr_256 | two-sided; no direction assumed |
| H4 | team | pr_ce_k2 vs edge_adaptive | two-sided; no direction assumed |

Holm correction over H1, H3, H4 (permutation p). H2 is judged by its interval.
With about 182 receivers the interval half-width is likely 4–6 points, so H2
may be inconclusive; that is then the reported result.

Statistics: instance-level bootstrap 95% interval (10,000 resamples), sign-flip
permutation test at instance level. Only instances complete for all compared
arms enter; the number dropped is reported. API failures are not wrong answers.

Stopping: the fixed instance list is run to the end. If quota stops the run,
the completed prefix is analysed and its size reported. No interim testing
changes the design.

All other comparisons are secondary and labelled so.
