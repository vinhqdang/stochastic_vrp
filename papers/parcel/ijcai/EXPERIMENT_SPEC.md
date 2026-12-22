# Experiment spec for the IJCAI version

Code: `code/team_benchmark.py` (new), `code/rcr_baseline.py` (new). Import from
`pipeline_agents.py`, `musique_benchmark.py`; do not change their behaviour.

## Data (disjoint from everything used so far)

USED = the 120 pipeline chains (`pipeline_agents.sample_instances(40)`) plus
instances 0-249 of `load_instances(None)`.
- **indep**: `load_instances(None, offset=250)` minus USED (expected 91
  instances, 182 receivers).
- **team**: validation chains with 3 or 4 sub-questions, minus USED and minus
  `indep`, `random.Random(1)` shuffle, 60 of each size (120 instances).
- **dev** (smoke tests, tuning, RCR training): MuSiQue *train* split only.

## Team setting (dependent agents, evidence spread over agents)

k agents answer the sub-questions in order; "#j" is replaced by agent j's
answer. The 20 paragraphs are dealt at random to the k agents
(`random.Random(instance id)`), sizes as equal as possible. An agent's prompt
is billed in full, own shard included. Arms choose which paragraphs agent j
sees; messages are the referenced upstream answers, except `full_history`.

| arm | paragraphs agent j sees |
|---|---|
| full_history | all 20, plus the full transcript so far |
| all_docs | all 20 |
| edge_oracle | own shard + the shard holding its gold paragraph |
| edge_adaptive | own shard + the one other shard with the highest max CE score |
| edge_static | own shard + shards kept by a fixed sender->receiver mask, per team size, learned on 500 dev chains by gold-delivery rate, keeping 50% of edges (AgentPrune-style one-shot pruning with a surrogate objective) |
| shared_ce_k3 | one set for all: top 3 by summed sigmoid(CE) over the sub-questions with "#j" removed |
| rcr_256, rcr_512 | RCR-Router Algorithm 1 at that budget (below) |
| pr_lex_k3 | own top 3, lexical |
| pr_ce_k1, pr_ce_k2 | own top k, cross-encoder on the resolved question |
| oracle | the gold paragraph |

## Independent setting

Same arms without edges and history: broadcast, oracle, none, shared_ce_k3,
rcr_256, rcr_512, pr_lex_k3, pr_ce_k1, pr_ce_k2, pr_ce_k3, judge_k1.
`judge_k1`: the evaluation model is given the question and all 20 paragraphs
(numbered) and returns the number of the single most useful one; that paragraph
is delivered. Its scoring tokens are recorded separately.
Prompt: `pipeline_agents.build_prompt`. Correctness: `musique_benchmark.em`.

## RCR-Router reimplementation (arXiv 2508.04903v5; no public code found)

- Selector, Algorithm 1 exactly: drop items longer than the budget; sort by
  score/length; add while it fits; return the better by total score of that set
  and the best single item. Scores in (0,1).
- Importance scorer: small MLP on frozen `all-MiniLM-L6-v2` embeddings
  [q*d, |q-d|] plus cosine, trained on MuSiQue *train* sub-questions (positives:
  supporting paragraph; negatives: the other paragraphs), AdamW lr 5e-4, weight
  decay 1e-4, batch 256, cosine schedule with 10% warm-up, as in the paper.
- Budget: fixed per arm. The paper's learned allocator picks from
  {512,...,4096}; the whole pool here is about 2,600 tokens, so only 512 is
  meaningful and 256 is added near the token cost of pr_ce_k2.
- Differences to report: MiniLM instead of text-embedding-3-small; no learned
  budget allocator; no iterative memory update.

Lengths for selection: `musique_benchmark.tokens_of`.

## Running

- `--setting {indep,team} --model M --arms ... --limit N --tpm T --workers W
  --out PATH --split {eval,dev}`; JSONL append, resumable by (id, arm[, agent]).
- Rate limiter on input tokens per minute (estimate, then correct with the
  reported count). Retry 429/5xx with backoff; honour the server retry delay.
  Stop cleanly on a *daily* quota error. Never print or store the key.
- Order jobs instance by instance so a partial run is balanced across arms.
- Failed calls are recorded as errors and never counted as wrong answers.
- Record per call: prompt/output/thought tokens, chosen paragraph idx, reply,
  prediction, correct, gold delivered, timestamp, reported model version.
- `--analyze`: accuracy, tokens, delivery rate per arm; paired differences on
  instances complete for all arms, instance-level bootstrap CI (10,000) and
  sign-flip permutation p; JSON summary.
- Raw JSONL for these runs is committed gzipped (`results/raw/*.jsonl.gz`).
