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

## Outcome (22 December 2026): gain gate failed, candidate dropped

MuSiQue development chains, exact match of the final answer, about 3.5 agents per chain.
Prototype code was a scratch script and is not kept in the repository.

| Policy | Gemma (120 chains) | tokens | Gemini (60 chains) | tokens |
|---|---|---|---|---|
| 2 paragraphs per agent | 48.3 | 1,225 | 56.7 | 1,148 |
| 20 paragraphs per agent | 48.3 | 9,359 | 58.3 | 9,081 |
| one-way escalation on UNKNOWN (known idea) | 48.3 | 3,543 | 61.7 | 2,436 |
| search with going back (candidate) | 39.2 | 4,603 | 56.7 | 3,048 |
| labelled evidence | 62.5 | 743 | 65.0 | 676 |

- Candidate minus escalation: Gemma -9.2 points [-15.0, -3.3], Gemini -5.0 [-11.7, 0.0].
- The prototype returned UNKNOWN when its search ran out, where escalation passes UNKNOWN on. That is a flaw of the
  prototype, but not the reason for the result: taking, for every chain, the better of the two answers gives
  49.2 (Gemma) and 61.7 (Gemini), so going back rescues at most one chain in 180.
- The prototype used fixed success probabilities. The belief update was not built, because the bound above leaves no room for it
  with this set of moves.
- Llama was not run for the gain gate.

Why there is no room (signal test, partial: 143 of 360 chains, three models):

- With the right upstream answer, the labelled paragraph is in the top 5 for 98.9% of dependent sub-questions (n = 283).
  Ranking is not the bottleneck once the chain is right.
- With the right upstream answer and the labelled paragraph present, agents still abstain in 20.0% of cases (n = 280). In a
  hand look at 14 abstentions with the evidence present, several labelled paragraphs do not state the answer (for example the place of birth of
  Silvio Berlusconi, whose paragraph is about a daughter born in Milan). Part of the abstention is label noise.
- The next agent abstains in 44.0% of cases after a wrong upstream answer (n = 50) and in 33.7% after a right one (n = 163): a weak signal.

Update: the signal test finished on all 360 chains. The labelled paragraph is in the top 5 for 98.1% of dependent
sub-questions with the right upstream answer (n = 780), and agents abstain in 16.5% of cases with it present (n = 765).
The next agent abstains in
48.0% of cases after a wrong upstream answer (n = 98) and in 27.0% after a right one (n = 507). The signal is therefore
clearer than the partial figures above suggested; it still does not carry a gain, because the bound of one chain in 180 comes
from the gain gate. The decision is unchanged.
