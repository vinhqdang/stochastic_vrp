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

## Amendment 1, 2026-12-22, before any call on the evaluation data

Paid API access became available, so the models are now served through
OpenRouter with a pinned provider and no fallback:

| Role | Model | Provider | Reasoning |
|---|---|---|---|
| main | `google/gemma-4-31b-it` | `parasail/fp8` | off |
| replication | `meta-llama/llama-3.3-70b-instruct` | `deepinfra/turbo` (fp8) | none |
| replication | `google/gemini-3.5-flash-lite` | `google-ai-studio` | off, if the provider accepts the setting |

Hypotheses, primary arm, statistics and instance lists are unchanged. H1–H4 are
decided on the main model. Each replication model is analysed in the same way,
with its own Holm correction, and reported whatever it shows. The three models
are not pooled. If a pinned provider becomes unavailable, the switch is recorded
here and affected arms are rerun in full, so that no comparison mixes providers.

## Amendment 2, 2026-12-22, after code review, before any call on the evaluation data

- The provider of `gemini-3.5-flash-lite` refuses to switch reasoning off, so
  that model runs with the provider's default setting. The reasoning tokens it
  reports are recorded.
- Paragraph order is one random order per (instance, agent), shared by all arms.
- `edge_static`: shards are dealt at random, so the learned edge scores are
  sampling noise. The arm is in effect a fixed random half of the edges and is
  reported as such, not as learned pruning. `edge_adaptive` and `edge_oracle`
  are the meaningful edge baselines.
- Each comparison uses the instances complete for its two arms.
- Failed calls are retried by resuming the run at most three times.
