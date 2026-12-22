# Triggering agents under a deadline (22 December 2026)

**Problem.** One task, a pool of agents, a checker that says pass or fail, and a deadline. Decide which agent to start, when to start the next
one while earlier ones are still running, and when to stop. Every started call is paid; when one passes, the rest are cancelled and pay only for tokens
already produced. Agents fail together. Goal: least expected cost for a required success rate by the deadline.

## Known work

| Work | What it covers | What it leaves out | Read |
|---|---|---|---|
| Belloni et al. 2606.07392 | Pandora index for model cascades | independent boxes, one at a time, no deadline | introduction, searched |
| Li et al. 2604.01086 | adaptive querying, binary labels, waiting times | independent outputs, no checker, no deadline | abstract, searched |
| Guo et al. 2611.31001 | adaptive routing with congestion | conditionally independent outputs, one at a time | abstract, searched |
| Dekoninck et al. 2410.10347 | optimal routing and cascading | one at a time | searched |
| Task cascades 2601.05536 | cascade order is min-sum set cover, greedy | one at a time, no deadline | search summary |
| 2602.08003; ThriftLLM 2501.04901 | choosing a set (the first with correlated errors) | no sequence, no time | search summary |
| Batched Pandora 2609.04059 | parallel batches | independent rewards | search summary |
| Pandora with time constraints 2407.15261, deadlines 2610.13775 | processing times, deadlines | sequential | search summary |
| Streeter, Golovin, Smith (2007, 2008) | algorithm portfolios, 4-approximation by greedy | minimises time; cost and deadline not found | search summary |
| 2606.07846 | speculative start of the next workflow step | not alternatives for the same task | abstract |

No paper was found with correlated failures, overlapping starts, cancellation, cost and a deadline together. The entries marked "search summary" must be read
in full before any novelty claim, Streeter-Golovin and Batched Pandora first.

## Check 1: do correlated failures matter? (RouterBench, 11 models, one at a time)

At a value of USD 0.01 per solved task, mean of 8 task groups, half fitted and half tested: a policy that assumes independent failures solves 95.7% at
USD 0.746 per 1000 tasks; the policy fitted on joint failures solves 94.9% at 0.346. At USD 0.1 per solved task both solve 95.9%, at 0.934 and 0.813.
Limit: with failure as the only feedback the optimal policy is a fixed order, so correlation alone is not a new problem.

## Check 2: does overlapping help under a deadline? (SPROUT test split, 13 models, MATH and MMLU-Pro)

Policy class: an order, and for each agent a patience d; the next agent starts when the current one ends or after d seconds. Fitted by local search on 450 tasks,
tested on 450 others, 3 splits, deadlines 12 s and 25 s, cost compared at equal success (80, 85, 90%): 36 comparisons per rule.

| Against | Cost saving when both reach the success rate | Other rule cannot reach it |
|---|---|---|
| all chosen agents at once | 4 to 44%, median 27% (35) | 1 of 36 |
| one at a time | 1 to 78% (22) | 14 of 36 |
| same class, fitted as if failures were independent | -24 to +49% (23) | 13 of 36 |

At a 6 s deadline (one split) the gain over starting all at once is close to zero.

Limits. Response times are **assumed**: recorded output tokens over an assumed speed per model with random noise, 0.6 s start delay. Prices are approximate list prices.
The checker is the recorded score, which is unrealistic for multiple choice. The simplest rival, one common patience for every agent, has not been tested, and neither have the published methods.

## Next gate (fixed now)

1. Read the search-summary entries in full.
2. Real response times and a real checker (code tasks with tests), at least 3 models.
3. Continue only if the saving at equal success is at least 10% over the best of: all at once, one at a time, one common patience; interval above zero.

Theory targets if it passes: hardness; an approximation bound for a greedy start schedule with correlated failures; a bound on what either extreme (all at once, one at a time) can lose.

Code: `../code/trigger/`. Data: `withmartian/routerbench`, `CARROT-LLM-Routing/SPROUT` (Hugging Face).

## Rules for the real-time check (written before the full run)

- Tasks: LeetCodeDataset (Hugging Face), 228 test problems and the 180 most recent medium or hard training problems, 408 in all. Checker: the test code of the data set, in a sandbox.
- Agents: 9 models through OpenRouter, one streamed call each per task. Response time, tokens and billed cost are recorded. A pilot of 10 tasks (USD 0.15) was used only to set prices and
  deadlines; Gemini 3.6 Flash was replaced by GPT-6.1 Terra after it because it would have exceeded the budget of USD 5.
- Deadlines: 5, 10 and 20 s. Success targets: 80, 90 and 95% of what all agents together solve by the deadline. Nine cells.
- Rules compared, all fitted by the same local search on one half of the tasks and scored on the other: all at once (best subset), one at a time (best order), one common patience, own patience per agent (ours).
- Cost of a cancelled call: input tokens in full, output in proportion to elapsed time. Second scenario: cancelled calls are billed in full.
- Measure: cost at equal success, read from the frontier obtained by varying the value of a solved task; ours against the cheapest rival in each cell, averaged over the cells.
  Interval: bootstrap over tasks with a new split and refitting each time.
- Pass: mean saving of at least 10% and an interval above zero.

## Outcome (22 December 2026): gate failed

**Reading.** Streeter-Golovin-Smith 2007: dependence across heuristics is covered (it works on the matrix of run times), but on one processor with suspend and resume, and without a deadline.
Batched Pandora: independent rewards, batches end together. Pandora over time and with deadlines: sequential, independent. Task cascades: sequential. 2602.08003 and ThriftLLM: choice of a set.
Added: Badita, Parag, Aggarwal 1911.05918 (staggered replicas): identical servers, independent times, no wrong results. These papers were read in their opening and model sections and searched
for the relevant terms, not line by line. No paper with all conditions was found.

**Data.** 408 tasks, 9 models, 3,672 calls; 403 tasks kept (the reference solution fails the checker on 5). Median response 0.5 to 12 s; success 7 to 86%.
Failures are strongly dependent: all nine fail on 6.9% of tasks, against 0.01% under independence. Billed cost of the recorded calls USD 3.73; the key shows USD 4.93 for the stage,
the difference being the replaced pilot model and calls that were cut off or retried.

**Saving of own patience per agent against the cheapest rival, mean over the nine cells (95% bootstrap interval):**

| Version | Cancelled calls | Saving |
|---|---|---|
| rules as fixed | output billed by elapsed time | -3.4% [-12.8, 6.7] (80 resamples) |
| rules as fixed | billed in full | -1.2% [-10.0, 5.4] (39) |
| corrected search | output billed by elapsed time | -5.0% [-18.4, 4.4] (78) |
| corrected search | billed in full | -3.8% [-15.2, 2.3] (79) |
| corrected search, scored on the fitting data | output billed by elapsed time | 0.5% [-3.4, 4.3] (44) |

The corrected search was added after the first result was seen: it forbids calling the same agent twice and also starts from the best common-patience rule. The last row is optimistic by construction and still
far below 10%. Runs that hit the time limit contributed the resamples they had finished. Cells that a rule cannot reach are left out of the averages, and the 95% success target is often out of reach for every rule.

**Why check 2 looked good.** It lacked the common-patience rival. On the SPROUT data with simulated times the saving is 28% against all at once and 12 to 15% against one at a time,
but -0.4% [-6.7, 7.5] (MATH, 38 resamples) and 3.1% [-6.9, 9.5] (MMLU-Pro, 14) against one common patience. Overlap helps there, and one fixed delay already gets the gain.

**What is left.** If the cheapest agent that solves each task were known in advance, 85.6% would be solved at USD 0.28 per 1000 tasks at 10 s, while the fitted rules pay about 1.04 for 80.6%. That gap is information about the
individual task (routing), and part of it is luck that no rule can know.

Code and outcomes: `../code/trigger/real/` (`outcomes.csv`; answers are not stored).

**Problem or algorithm?** All 390,969 schedules of up to 4 agents (patience 0, D/8, D/4, D/2, none) were enumerated and scored on all 403 tasks, with output of cancelled calls billed by elapsed time.
Room of the best schedule over the best one with a common patience, at success targets 80 / 90 / 95%: 5 s 0.5 / 4.4 / 14.1%; 10 s 0.0 / 1.1 / 15.3%; 20 s 0.0 / 2.8 / 5.3%; mean 4.8%.
This is optimistic (best of all schedules on the scoring data) and the mean is still below 10%, so within fixed schedules the problem has little room. Only the 95% target at 5 and 10 s exceeds 10%.
Schedules that use information about the individual task are not covered. Script: `exact.py`.

## Information about the individual task (22 December 2026): gate failed

Rule stated before the run: continue only if using the task text and the first agent's failure saves at least 10% over fixed rules. Same outcomes, no new model calls. Tasks were put in three groups and each group got its own schedule
(common patience), fitted on half of the tasks and scored on the other half; 80 splits, deadlines 10 and 20 s, targets 80 and 90%.

| Grouping | Saving over one fixed schedule (range over splits, 2.5 to 97.5%) |
|---|---|
| hardness predicted from the text (word features, ridge regression, out of fold) | -9.0% [-29.8, 3.5] |
| LeetCode difficulty label | 1.1% [-16.2, 14.7] |
| true hardness (share of the nine models that succeed; not available in practice) | 6.4% [-14.1, 20.8] |

Predicted and true hardness correlate at 0.33. After gemma31 fails (111 tasks), text and error type predict the success of the two strongest models with AUC 0.65 (haiku) and 0.72 (terra); this signal was not turned into a schedule.
Limits: about 200 tasks for fitting, so about 67 per group, and simple word features.

**Relation to known problems.** With a checker, known success rates and paid calls, the undelayed version is Pandora's box with 0/1 rewards; with dependent failures it is Pandora's box with correlations / min-sum set cover,
where constant-factor results exist (Chawla et al. 2020, 2023; Gergatsouli and Tzamos 2023; Bansal, Huang and Zhu 2025, as cited in 2610.13775, not read). It is not the secretary problem: the order is chosen, calls cost money and there is no comparison by rank.

**Decision proposed to the author:** stop the search for a scheduling algorithm in PARCEL.
