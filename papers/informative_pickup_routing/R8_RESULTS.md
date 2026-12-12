# R8 results: answers to internal review round 8 (no new runs)

Script: `python3 run_r8_stats.py` (paper directory, about 5 s). Output: `manuscript_results/r8/r8_tables.md` and `r8_*.csv`.
Inputs: the headline run, the R5 skm/cert files and the R7 timing rerun. Seconds are headline-machine seconds. The combined-bound seconds of each cell are its headline screen seconds times its combined-bound share in the R7 rerun.

## A. Bound against search where the search finished (M3)

| cells | n | combined bound (s) | exact search (s) | ratio | cells where bound is faster |
|---|---|---|---|---|---|
| search finished | 6,689 | 2,988 | 1,033 | **2.9** | 18.9% |
| finished + certified | 8,968 | 3,040 | 1,046 | 2.9 | 21.2% |
| search unfinished (2 s cap) | 768 | 1,288 | 1,542 | 0.84 | 75.4% |
| all with a search (paper's 1.7×) | 9,736 | 4,328 | 2,588 | 1.7 | 25.5% |

The two-second cap does not flatter the claim; it softens it.

- On the cells whose search finishes (the fair comparison), the bound costs **2.9×** the search.
- Only on the 768 capped cells is the bound cheaper than the capped search (0.84×). Those are the cells where a search to completion would take longer still.
- The claim "certifies but saves no time" holds more strongly on finished cells. It stays conditional on this implementation and on the cap.

## B. Why (v) rather than (iv) (S1)

Does the LP proposal pick the exact-search plan? (Base cells; the exact-search plan is fitted-optimal where the search finished.)

| | Jilin | Yantai | Shanghai | Hangzhou | Chongqing | Pooled |
|---|---|---|---|---|---|---|
| search finished | 94.8% | 82.2% | 87.4% | 69.8% | 80.2% | **84.3%** (6,689) |
| search unfinished (best plan found in 2 s) | 68.8% | 33.3% | 22.5% | 18.7% | 19.6% | 21.6% (768) |

`sk_lp_rounded_cost` is the LP's own policy cost under a different evaluation, so it cannot be compared with `exact_cost`. Plan agreement is the clean comparison.

Reading:

- On small cells, the LP misses the fitted optimum on 16% of them.
- Despite this, (iv) and (v) cannot be told apart on realised cost: −0.036 pp [−0.098, 0.028].
- (iv) costs 89 s against 2,619 s.

Honest statement: the data support (iv) as well as (v). Choose (v) when a per-cell proof of fitted optimality is wanted on the small cells. Choose (iv) when compute matters. The paper should present both and not rank them on realised cost.

## C. City gains under the pipelines (S2) (% of prior cost; Holm over five cities within pipeline)

| city | (0) | (v) | (iv) |
|---|---|---|---|
| Jilin | 2.00 [0.25, 3.74], Holm 0.10 | 1.92 [0.13, 3.67], 0.13 | 1.97 [0.16, 3.74], 0.12 |
| Yantai | 1.48 [0.85, 2.10], **0.001** | 2.78 [1.90, 3.62], **0.001** | 2.65 [1.76, 3.49], **0.001** |
| Shanghai | 0.15 [−0.07, 0.37], 0.56 | 0.34 [−0.14, 0.82], 0.50 | 0.33 [−0.16, 0.81], 0.56 |
| Hangzhou | 0.23 [−0.20, 0.66], 0.56 | 0.20 [−0.34, 0.75], 0.95 | 0.14 [−0.46, 0.73], 1.00 |
| Chongqing | −0.32 [−0.87, 0.21], 0.56 | 0.03 [−0.92, 0.93], 0.95 | 0.05 [−0.88, 0.96], 1.00 |
| Pooled | 0.44 [0.23, 0.65] | 0.76 [0.48, 1.03] | 0.72 [0.42, 1.02] |

Under (v) and (iv), Chongqing moves from negative to about zero. Shanghai roughly doubles but stays non-significant. The city ranking is therefore partly a consequence of filling skipped cells with zero.

What does not change: after Holm, only Yantai is significant under any pipeline, and Jilin is the only other city whose raw interval excludes zero.

## D. Improvable cells (S3)

6,799 base cells change plan. Two denominators are possible:

- **60.5%** of the 11,245 uncertified base cells. This includes 3,788 skipped cells where no search ran.
- **91.2%** of the 7,457 cells where the search ran.

Per city, of the searched cells: Jilin 93.5%, Yantai 95.4%, Shanghai 89.8%, Hangzhou 84.0%, Chongqing 91.5%.

## E. City-level contrasts with Holm over all 15 (S4)

| contrast | city | pp [CI] | raw p | Holm (15) |
|---|---|---|---|---|
| (iv-c) − (v) | Yantai | −0.759 [−1.181, −0.342] | 0.0006 | **0.008** |
| (v) − (0) | Yantai | 1.293 [0.718, 1.865] | 0.0002 | **0.003** |
| (iv) − (v) | Yantai | −0.131 [−0.274, 0.002] | 0.054 | 0.70 |

All other 12 city-level contrasts have Holm p = 1.00. Both Yantai findings survive a 15-way Holm. They remain exploratory because the pipelines were defined post hoc.

## F. Other numbers for the revision

- **S6.** 67.6% of the certificate-adopted changes lose (R5, `r5_numbers.txt`).
- **n1.** Report Yantai's Holm p in Table 4 as 0.001. The raw p is 0.0002, which is the resolution of 10,000 resamples.
