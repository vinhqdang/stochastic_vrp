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

## Amendment 3, 2026-12-22, key-value sharing, before any run of it on the evaluation data

Added after H1–H4 were evaluated, so this part is secondary. It does not change H1–H4.

- `code/kv_sharing.py`: KVComm (arXiv 2510.03346) reimplemented from the paper, not the authors'
  code. Sender and receiver are the same model, Llama 3.2 3B Instruct (`unsloth/Llama-3.2-3B-Instruct`,
  a mirror of the official weights), one T4 GPU, fp16, greedy decoding, at most 160 new tokens.
- Data: the 182 receivers of the independent setting, with the paragraph sets recorded in the main run.
- Arms: nothing; text of all 20, of CE top 2, of the shared top 3, of the labelled paragraph; key-value
  pairs of all 20 paragraphs at 30, 50 and 70% of the layers; of CE top 2 at 50 and 70%.
- Layers: the paper's attention score (alpha = 1 for Llama), 8 calibration receivers from MuSiQue train.
- Open detail of the paper: whether receiver positions start after the context or at 0. Chosen on 32
  other train receivers: higher accuracy at 70% of the layers; if tied, at 100%; if tied, after the context.
- Comparisons: KV all 70% vs text CE top 2; KV all 70% vs text all; KV CE top 2 70% vs text CE top 2.
  Instance-level bootstrap and sign-flip test as before; no correction. Reported whatever they show.

## Amendment 4, 2026-12-22, key-value sharing, before its evaluation results were looked at

- Development run (32 train receivers): sharing all layers matched text (0.78 and 0.78), but 70% of the
  layers gave 0.16, far below what the KVComm paper reports for this model family. The evaluation run
  had just started; it was stopped and its output deleted unread.
- Cause: the attention score included the beginning-of-sequence token, which absorbs most attention in
  many layers, so the score ranked layers by this and not by content. On 16 train receivers, 70% of the
  layers gave 0.125 with that token and 0.625 without it (50%: 0.06 and 0.38; scores with a Gaussian
  prior added were not better: 0.625 and 0.31; the prior alone: 0.19 and 0.06).
- Change: the token is excluded from the score. Everything else in Amendment 3 stands. Positions start
  after the context, by the rule of Amendment 3 and as the paper's appendix prescribes.

## Amendment 5, 2026-12-22, second benchmark and stronger shared baselines, before any call on them

Planned after all results above were known. H5–H8 form a new family with its own Holm correction and do
not change H1–H4. The MuSiQue team questions were used before; only the new arms on them are new.

**Why.** Every result so far comes from MuSiQue, and the shared baseline held three paragraphs. A system
whose provider discounts repeated prompt prefixes could afford a larger shared set for the same bill.

**Data.** 2WikiMultihopQA (`xanhho/2WikiMultihopQA`, revision 612bc503, `dev.parquet`), type
`bridge_comparison`, relations director then date of birth, date of death or country of citizenship. An
instance is kept if it has 4 evidence triples whose subjects match the 4 distinct supporting titles in
order, the two chains link up, and the pool has its native 10 paragraphs. After a shuffle with seed 1,
instances are taken greedily such that no film or director repeats: the first 200 are the evaluation
set, the next 20 the development set. No paragraphs are added to the pool.

**Team ("wiki").** Agents 1 and 2 answer `film >> director`; agents 3 and 4 answer `#1 >> relation` and
`#2 >> relation`; agent 5 answers the original question from the four answers alone, without
documents, in every arm. Prompts and models as before.

**Outcomes.** Primary: share of agents 3 and 4 that are correct, per instance. A date is correct if
day, month and year in the gold answer all agree with a date in the prediction; countries use the
existing containment rule. Secondary: agent 5 correct (chance is about one half).

**New arms.** All per-receiver arms are as before. With n receivers of documents (the length of the
chain in MuSiQue, 4 in 2Wiki) and k = 2 paragraphs each, a shared set of m paragraphs costs
m(1 + (n-1)g) when a repeated copy is billed at g, against kn for separate selection.
- `shared_cov_g50`, `shared_cov_g10`: m = floor(kn / (1 + (n-1)g)) for g = 0.5 and 0.1, thus the
  same bill as `pr_ce_k2`. Paragraphs are taken round-robin from the CE rankings of the
  sub-questions ('#j' removed), so that every sub-question is covered; one fixed order for all agents.
- `grow_k2`: a shared context that only grows. Agent j appends the CE top 2 for its resolved question,
  if not yet present, and reads everything appended so far, in order of arrival.

**Arms run.** 2Wiki: none, all_docs, oracle, shared_ce_k3, shared_cov_g50, shared_cov_g10, grow_k2,
pr_ce_k1, pr_ce_k2, rcr_256. MuSiQue teams: shared_cov_g50, shared_cov_g10, grow_k2, compared with the
recorded pr_ce_k2.

**Hypotheses (Gemma; two-sided sign-flip, Holm over H5–H7).**
- H5: 2Wiki, pr_ce_k2 > shared_cov_g50.
- H6: 2Wiki, pr_ce_k2 > shared_cov_g10.
- H7: MuSiQue teams, pr_ce_k2 > shared_cov_g10.
- H8: 2Wiki, pr_ce_k2 is not worse than grow_k2 by more than 5 points (lower 95% limit).

Llama 3.3 70B and Gemini are replications. The bill is reported in full-price token equivalents at
g = 1, 0.5 and 0.1, computed from the prompts, together with the cached tokens that providers report.
Agent 5 is excluded from the bill. All results are reported, whatever their direction.

## Amendment 6, 2026-12-22, after 20 development instances of 2Wiki, before any call on its evaluation set

- Scoring: the gold country is sometimes an adjective and sometimes a name ("Italian", "America"). A
  prediction is correct if it contains any form of the same country in a fixed table (`wiki2.COUNTRY`).
- What the development set showed (Gemma, 20 instances, agents 3–4): all_docs and grow_k2 0.95,
  pr_ce_k2 0.90, shared_cov_g10 0.75, shared_cov_g50 0.18. H5 is therefore close to certain: a set
  fixed in advance cannot name the directors. It is kept because it was announced.
- This suggests that the gain comes from selecting after the earlier answers are known, not from
  separate contexts. Added secondary comparisons on both benchmarks: grow_k2 - shared_cov_g10
  (effect of timing) and pr_ce_k2 - grow_k2 (effect of separate contexts).

## Amendment 7, 2026-12-22, a fixed shared set that follows links, before any call with it on evaluation data

- Internal review after H5–H8 were evaluated found that in 2Wiki each film's paragraph names its
  director and the director's page is in the pool. A set fixed in advance could follow this link, so
  H5–H7 only concern sets built from the unresolved sub-questions.
- New arms `shared_link_g50`, `shared_link_g10`: as `shared_cov`, but the ranking for a sub-question
  that refers to agent j starts from agent j's own top paragraph (by the same rule, so links chain).
  Its text (600 characters) replaces '#j' in the CE query; paragraphs whose title (trailing parenthesis
  removed, more than three characters) occurs in it come first, itself last. No model call is used.
- On 20 development instances of 2Wiki the set for g = 0.1 contained the needed paragraph for 95% of
  agents 3–4 (shared_cov 75%; without the title rule 80%), so the title rule was kept.
- Comparisons, secondary, both benchmarks, three models: pr_ce_k2 and grow_k2 minus shared_link_g10,
  and shared_link_g10 minus shared_cov_g10. If the link-following set is within about 5 points of late
  selection on a benchmark, the paper will say that late selection is not needed there.

## Amendment 8, 2026-12-22, same-title paragraphs in the link rule, after the Amendment 7 results, before any call with the corrected rule

- A code review after the Amendment 7 runs found that `shared_link` treats another paragraph with the
  title of the parent's own article as a link. MuSiQue pools often hold several such paragraphs (79 of
  the 120 evaluation instances have a repeated title), so the baseline may have been handicapped there.
- New arms `shared_link2_g50`, `shared_link2_g10`: identical, except that a paragraph with the parent's
  own title does not count as linked. (As in Amendment 7, the CE query holds the first 600 characters of
  the parent; titles are matched in its full text.)
- On 60 MuSiQue development instances both rules delivered the needed paragraph to the same number of
  dependent agents (85 of 129 at g = 0.1, covering set 71; 56 at g = 0.5, covering set 36).
- MuSiQue: both arms are run on all 120 instances and three models. 2Wiki: they are run on the instances
  whose set changes; elsewhere the prompts are identical and the recorded results are reused.
- The comparisons of Amendment 7 are repeated with the corrected rule. The corrected rule is the one
  reported as the link-following set; the results of the first rule are reported next to it.
