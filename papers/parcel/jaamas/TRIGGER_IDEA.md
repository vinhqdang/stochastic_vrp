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
