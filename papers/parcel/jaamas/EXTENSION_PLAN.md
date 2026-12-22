# Journal extension: Autonomous Agents and Multi-Agent Systems (JAAMAS)

Decision 2026-12-22: IJCAI 2027 dropped, extend the paper for a journal.

## Venue facts (journal pages read 2026-12-22)

- Springer, official journal of IFAAMAS. Impact factor 2.4 (2025); median
  submission to first decision 9 days (this includes desk decisions).
- Hybrid. **Choose the subscription route: no charge.** Open access costs
  USD 3,390.
- Submit any time as a regular article. A collection *Engineering Agents and
  Multi-Agent Systems in era of Generative AI* is open without a deadline; read
  its scope before choosing it.
- **Information sheet (1–2 pages) is mandatory**; incomplete ones are returned
  without review. It asks for the main claim and why it matters to the field,
  the precise evidence, the closest papers by others, and prior publication.
- Abstract 150–250 words, 4–6 keywords, LaTeX accepted (Springer Nature
  template), editable sources required.
- **LLM use must be documented in the Methods section**; copy editing alone need
  not be declared. The author is accountable for the final text.
- Papers accepted within the 12 months before the AAMAS notification date can be
  presented at AAMAS (IFAAMAS partnership).
- No conference version was published, so there is no overlap to declare.
  Whether to mention the AAMAS rejection in the cover letter is the author's
  choice; the reviewer pool may overlap.

Fallback: JAIR (no fees, open access). It rejects resubmissions without
extensive revision; its AI policy has not been found yet.

## Thesis

When several agents need different parts of a common pool, three decisions set
cost and quality: share or select per receiver, how to score relevance, and
whether to personalise budgets. We show when each one matters, by analysis and by
experiment.

## Extension beyond the conference manuscript

| | Work | Answers | State |
|---|---|---|---|
| A1 | T1 break-even demand with cache pricing; T2 bound on the gain from personalised budgets (`../ijcai/THEORY_V2.md`) | theory elementary | proved, checked numerically |
| A2 | T1 as an algorithm: shared prefix plus private suffix, under one budget; quality guarantee or hardness, with saturation | theory elementary | done as Proposition 2 (one common prefix, additive values); context-length saturation not covered |
| A3 | T2 tested on data: estimate slope spread from scores, compare the bound with the realised gain | links theory to experiment | done, `code/budget_value.py`, manuscript Table 7 |
| B1 | Pre-registered run on untouched data (`../ijcai/PREREGISTRATION.md`), Gemma 4 31B | small sample, one model family | done on three models, 0 failed calls |
| B2 | RCR-Router reimplementation; edge pruning; LLM judge | closest methods missing | done |
| B3 | KVComm on an open-weight model (GPU, Colab), as a separate comparison in latency and transferred bytes, not billed tokens | closest methods missing | done: KVComm-style sharing reimplemented, `code/kv_sharing.py`, Llama 3.2 3B on a T4; manuscript Section 7.8 |
| B4 | A second QA benchmark | one benchmark | done: 2WikiMultihopQA teams, `code/wiki2.py`, Amendments 5 to 8 |
| B5 | One task that is not question answering, with a joint decision | "still a QA proxy" | partly: joint decision on 2Wiki; still QA, stated as a limitation |
| B6 | Cost with prompt caching, shared prefix vs private contexts | tokens are not cost; tests T1 | computed bills done; invoiced bills not measured, stated as a limitation |
| B7 | Rerun rebuttal-phase results whose raw logs are lost | reproducibility | to do; needs paid API |
| C | New manuscript `parcel_jaamas.tex` in the Springer template, no influence-maximisation framing; information sheet; cover letter | presentation | draft complete, `parcel_jaamas.tex` |

Order: B1 and B2, A3, A2, B5, B4, B6, B7, B3, then C. B5 decides whether the
paper reads as a multi-agent paper; if no suitable task works, say so and scope
the title to context routing.

The per-review table in `../ijcai/REVISION_PLAN.md` stays valid as the checklist
of AAMAS comments. Its venue section and its rule that no prose may be drafted
apply to IJCAI only.
