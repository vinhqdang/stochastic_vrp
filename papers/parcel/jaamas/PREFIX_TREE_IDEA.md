# Candidate algorithm: prefix trees with extra deliveries (22 December 2026)

**Problem.** n agents, each needs a set of documents. Documents may be placed in any order in each prompt. A token that repeats
an earlier prompt's prefix is billed at price g < 1. A group S that shares a document at the same prefix position costs
1 + (|S| - 1)g per token. Agents may also receive documents they do **not** need, if this keeps a prefix common.
Choose a hierarchy of agent groups and, for each document, the groups that receive it, at minimum bill.

**Known** (abstract and parts read): choosing orders for exact need sets is equal to choosing one binary hierarchy; O(3^m) exact algorithm and a
1/2-approximation of the saving by clustering on common intersections (2609.13692). Reordering for analytics: GGR
(2403.05821), SOLO (ICML 2026, abstract only). For RAG: CacheWeaver (2606.19667, not read beyond the summary).
Our draft has the case of one shared prefix plus private text. **Not found in this search:** the tree version with extra
deliveries. 2609.13692 must be read in full, SOLO and CacheWeaver too, before any claim.

**Headroom on synthetic needs** (no model call; bill of input documents only; saving against the better of the published tree
greedy with exact deliveries and the optimal single shared prefix):

| Agents | Topics | need in / outside topic | g = 0.10 | g = 0.25 |
|---|---|---|---|---|
| 6 | 2 | 0.85 / 0.05 | 15.2% | 7.3% |
| 12 | 3 | 0.70 / 0.10 | 20.8% | 8.6% |
| 24 | 4 | 0.70 / 0.10 | 24.2% | 12.7% |
| 36 | 6 | 0.70 / 0.10 | 23.2% | 8.8% |
| any | any | 1 / 0 (clean groups) | 0% | 0% |
| 24 | none | 0.50 / 0.50 | 1.7% | 6.6% |

At g = 0.5 the exact runs up to 6 agents save 0 to 3%. The gain needs groups that overlap imperfectly and a low cache price.
Five random instances per row, no intervals. Scripts: `../code/prefix_tree/`.

**Theory targets.** Hardness; approximation of the greedy that merges by padded saving; a family on which both baselines are worse by
an unbounded factor (leave-one-out inside each of k groups looks promising: exact trees fragment, a single prefix pays for all groups).

**Can fail because of:** (1) harm from extra documents, which must enter the objective as a cost per unneeded token; (2) real need sets
may be too clean or too random; (3) cache write surcharge, minimum cacheable length and expiry; (4) output tokens are not reduced.

**Gate.** Need sets from real data, not synthetic. Continue only if the saving over both baselines is at least 10% at g = 0.1 and the
accuracy loss from the extra documents, measured with the three models, has an interval that excludes a loss above 2 points.
