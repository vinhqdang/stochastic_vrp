# IJCAI 2027 revision plan

## Venue facts (official pages read 2026-12-22)

| Item | Value |
|---|---|
| Abstract | 4 Jan 2027 AoE = **5 Jan 2027, 18:59 GMT+7** (no placeholder abstracts) |
| Full paper, supplement, author information | 11 Jan 2027 AoE = **12 Jan 2027, 18:59 GMT+7** |
| Summary reject / response / decision | 25 Feb / 30 Mar–2 Apr / 21 Apr 2027 |
| Length | 7 pages body + 2 pages references and statements; strict |
| Site | ChairingTool, main track; ORCID validation compulsory |
| Fee | USD 100, waived if no author is on another IJCAI 2027 submission |
| Reciprocal reviewer | mandatory; a qualified author must be named (5 full papers in the listed venues), else request an exemption |
| Review | double-blind; supplement up to 50 MB, anonymised, incl. PDF metadata |
| In person | an author must present in Kyoto or Hengqin |

Sources: 2027.ijcai.org (main-track call, submission process, reciprocal
review policy, reproducibility), ijcai.org/generative_ai_policy,
ijcai.org/authors_kit (`ijcai27.sty`).

## AI policy: this constrains how the paper is written

Policy of 9 Dec 2026: "Authors write the text of the paper themselves. They may
use LLMs and other AI tools to polish it [...] but not to generate it, even as
a first draft that they then revise." AI help with proofs, code, experiments
and analysis is allowed, but must be labelled where it appears and described in
a **Use of AI statement** (tool names, purpose, how checked).

Consequences:
1. The author writes the prose. `parcel_ijcai.tex` holds structure, statements,
   tables and lists of facts to cover, not paragraphs.
2. Text in the AAMAS `parcel.tex` may be reused only where the author wrote it.
   `STATUS.md` items 9–11 record assisted rewrites of many passages.
3. The Use of AI statement is required and must be accurate. It stays in the
   published version.

## What the paper should say now

1. Per-receiver selection beats one shared set (+19 to +24 points; two model
   families, held-out data, dependent chains), and by how much depends on
   demand overlap and cache price (T1).
2. A standard cross-encoder removes most of the gap to sending everything, at
   roughly 7–24x fewer tokens. No detectable loss, with the interval stated.
3. Personalised budgets add little with real scores. T2 says why: their gain is
   bounded by how far scores separate receivers' marginal values.

Dropped: influence maximisation, "quadratic" growth, the 2.6x headline, "free",
"no cost in approximability", Prop. 3 as a proposition.

## Every review point

Status: DONE = result exists; RUN = new experiment; WRITE = author text.

| # | Source | Point | Action | Status |
|---|---|---|---|---|
| 1 | Meta, r7t8, jkMC | Theory elementary | T1 and T2 lead the theory; Prop 1 becomes a special case of T1; Prop 2 one line; Prop 3 a remark or cut; Prop 4 / Cor 5 credited as standard | statements DONE and checked numerically; author to verify proofs |
| 2 | Meta, r7t8, jkMC | Closest methods not compared: RCR-Router | Reimplemented from its Algorithm 1 with a trained scorer, both settings | RUN |
| 3 | Meta, r7t8 | AgentPrune | Evidence-over-agents setting where edges carry documents; static learned mask, adaptive edge, oracle edge | RUN |
| 4 | Meta, r7t8 | KVComm | Not run: shares attention key–value pairs, needs open weights at both ends, no billed text tokens. State this and position as complementary | WRITE |
| 5 | r7t8 | Standard reranker missing | Cross-encoder and bge arms | DONE |
| 6 | r7t8 | LLM relevance judge missing | `judge_k1`, with its own token cost counted | RUN |
| 7 | r7t8, jkMC, DXj8 | Not a multi-agent system | Dependent chains with accumulated history (DONE); evidence spread over agents (RUN) | DONE / RUN |
| 8 | jkMC | Still a QA proxy | Remains a limitation; say it once, plainly | WRITE |
| 9 | DXj8 | Quadratic growth untested | Claim dropped; report measured 4964/8325/11188 tokens at 2/3/4 agents (different chains) | DONE |
| 10 | DXj8, jkMC, r7t8 | 2.6x headline unsupported | New headline from the pre-registered run | RUN |
| 11 | DXj8, r7t8 | Weak matched baseline | Same scorer both sides: +7.5 [+3.3,+11.7]; shared set gets more tokens | DONE, repeated in RUN |
| 12 | DXj8, r7t8 | One small model family | Llama-3.3-70B (60 instances) DONE; Gemma 4 31B on fresh data RUN | DONE / RUN |
| 13 | r7t8 | 60 instances, k not tuned on a separate split | Held-out 120 instances; new run pre-registered with fixed primary arm | DONE / RUN |
| 14 | jkMC, r7t8 | Bottleneck claim under-tested | Score interpolation, scorer comparison, T2 | DONE |
| 15 | jkMC | Additive utilities | Scope of Prop 4 stated; conjunctive example; chains are not additive | DONE; WRITE |
| 16 | DXj8 | "No cost in approximability" overstated | State conditions: integer costs, oracle at every level; saturation hardness open | WRITE |
| 17 | jkMC | What is new beyond RCR-Router | Same problem; new: when sharing beats routing (T1), when budgets help (T2), direct comparison | WRITE after RUN |
| 18 | r7t8 | IM framing a straw man | Removed; IM citations go with it | WRITE |
| 19 | r7t8 | Defensive, hedged; cut Section 4 | One limitations paragraph; interval stated once per result | WRITE |
| 20 | r7t8, jkMC | Table 4 caption, script paths, "unnamed" scorer | Paths move to the supplement README; provenance note there; scorer named `gemini-embedding-001` | skeleton DONE |
| 21 | r7t8 | Stale TL;DR and abstract | ChairingTool abstract pasted from the final PDF | at submission |

## Corrections to carry into the new text

- The posted rebuttal called cross-encoder top-3 "fixed in advance". It was not:
  k = 1, 2, 3 were all run and top-3 was singled out afterwards. Report all three.
- The cross-encoder was chosen after measuring recall on data that included the
  "held-out" 120 instances. The pre-registered run is on untouched instances.
- 15 of the 120 pipeline chains also occur in the first 250 branching instances
  (4 in the held-out 120). The new sets have no overlap.
- Llama token counts use Gemini's tokenizer.

## Raw data

Per-call logs of the rebuttal runs were not committed and are lost; only
summaries remain. New runs commit gzipped logs. A result resting on a summary
only should be rerun or marked as such in the supplement.
