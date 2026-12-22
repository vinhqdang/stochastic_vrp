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

## Outcome (22 December 2026): gate failed on real need sets

**Reading.** 2609.13692 read in full except part of its reference list and appendix; CacheWeaver: method and related work read, results searched;
ContextPilot (MLSys 2026, 2511.03475) searched for the relevant terms; SOLO: abstract only, the full text could not be opened. In all of them the content
of each prompt stays the set it needs (ordering, and in ContextPilot de-duplication). Extra deliveries were not found. One remark for the record: with exact deliveries the bill is
(1 - g) times the trie cost plus a constant, so the cache price does not change the best tree; it matters only once extra deliveries are allowed.

**Need sets.** BM25 lists (top k) for the queries of NFCorpus and SciFact, the source used in 2609.13692. A topic team is a random query and the queries whose
top 30 overlaps it most. Saving in input document tokens (words x 1.35) at g = 0.1, against the better of the published tree greedy and the optimal single prefix, 20 teams, 95% bootstrap interval:

| Agents | k | NFCorpus | SciFact |
|---|---|---|---|
| 8 | 8 | 6.2% [4.3, 8.2] | 4.7% [2.9, 7.3] |
| 8 | 16 | 8.5% [6.7, 10.2] | 6.7% [5.0, 8.4] |
| 8 | 30 | 9.1% [7.6, 9.7] | 8.8% [7.4, 10.2] |
| 24 | 8 | 5.2% [4.0, 6.7] | 4.3% [3.4, 5.2] |
| 24 | 16 | 6.6% [5.1, 8.5] | 5.5% [4.7, 6.7] |
| 24 | 30 | 7.8% [6.3, 9.4] | 7.4% [6.4, 8.4] |

At g = 0.25 the saving is 1 to 3%, and for random teams under 1%. Extra text is 10 to 32% of the private volume at g = 0.1.
A better algorithm cannot help: with 6 agents all 945 trees were enumerated, and the optimal padded tree saves 2.4 to 6.8%, the same as the greedy to
within 0.1 points.

No setting reaches 10%, so the accuracy test was not run and no model was called. The synthetic generator overstated the gain, as 2609.13692 also reports for its own
synthetic workload. Need sets come from retrieval lists; agents with other kinds of needs were not tested.

Reproduce from `../code/prefix_tree/`: `retrieval_needs.py`, then `teams.py nfcorpus 24 16 topic 20` and `exact.py nfcorpus 6 8 topic`.
