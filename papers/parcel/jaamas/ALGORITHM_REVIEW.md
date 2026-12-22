# Literature check for a new algorithm (22 December 2026)

Question: which part of "buy context step by step, stop, and go back when a later agent is stuck" is still open?

Depth of reading: **[A]** abstract read on arXiv, **[P]** parts of the paper read, **[S]** search summary only.
Nothing marked [A] or [S] may support a detailed claim in the manuscript before the paper is read.

## Taken: do not claim

| Idea | Who has it | Read |
|---|---|---|
| Learned stopping of iterative retrieval (finite-horizon MDP, MuSiQue) | Stop-RAG, arXiv 2510.14337 | A |
| Training-free stopping | TASR 2606.13814; HALT 2608.02009 | A |
| Judge sufficiency, name the gap, retrieve again | S2G-RAG (ACL 2026) 2604.23783; SURE-RAG 2605.03534; Certify 2610.34684 | S; A; A |
| Repair of the evidence set under a token budget | AdaGATE 2605.05245 (HotpotQA only) | A |
| Query-dependent number of passages | TAA-k 2606.11907 | A |
| Abstain first, then retrieve | Feng et al. 2402.00367 | S |
| Cost-aware stopping over a ranked list, heterogeneous costs | CAM-DF 2607.27083 | A |
| Backtracking between agents in multi-hop QA, with verifier and supervisor agents | ReAgent (EMNLP 2025) 2503.06951 | P |
| Tree search over intermediate answers | ARISE (ACL 2025); MZQA 2409.19382; WLTS 2611.36539 | P; A; A |
| Several candidate answers per sub-question | BeamAggR 2406.19820; ProbTree | S |
| Index policy on a search tree when the reward is observed | Boodaghians et al. 2002.06968; applied to agents in 2510.12066 | A; P |
| Role-based context under token budgets | RCR-Router 2508.04903 | P |
| Re-running a stage on a guessed input, priced in dollars | 2606.07846 | A |

"Escalate on UNKNOWN", "optimal stopping for retrieval" and "backtracking for multi-hop QA" are therefore not contributions by themselves.

## Apparently open (not found in this search; absence is not proof)

1. **Going back without a verifier.** ReAgent pays extra agents to detect conflicts, and tree search scores
   nodes. No paper was found that uses the abstention of the next agent, which is already paid for, as a noisy test
   of the previous answer.
2. **Where to spend the next token across the whole chain.** Stopping papers decide for one reader: more or stop.
   Here the choice is between more context for the stuck agent and more context for any earlier agent.
3. **Optimality when success is not observed.** The tree-ordered Pandora results assume that opening a box shows its
   value. Here an answer can be wrong without any sign (false acceptance).

## Candidate

Keep a belief on each intermediate answer, update it from abstentions downstream, and spend the next tokens at the
node with the largest probability of completing a correct chain per billed token. Theory target: an index rule for
chains with false acceptance, and the condition on the false-acceptance rate under which going back is worth its price.

## Gate on development instances only

The candidate is dropped if either fails:

- **Signal:** abstention downstream must be clearly more frequent after a wrong upstream answer than after a right one.
- **Gain:** the policy must beat the strongest simple baseline, including "read everything" and one-way escalation
  on UNKNOWN, in accuracy at no more tokens, with an interval that excludes zero on pooled models.

Baselines that a referee will ask for: Stop-RAG or TASR as a stopping rule, ReAgent-style verification, one-way escalation.
