# AAMAS 2027, submission 106: decision and final reviews

Received 2026-12-22: **Reject**, not recommended for Findings.
Final scores (Proceedings/Findings): DXj8 6/7, jkMC 5/5, r7t8 5/4.
Meta-review, reviews and the posted replies, as shown on OpenReview.

---

Meta Review of Submission106 by Area Chair udGV
Meta Reviewby Area Chair udGV08 Dec 2026, 22:14 (modified: 22 Dec 2026, 02:34)Senior Area Chairs, Area Chairs, Authors, Reviewers Submitted, Program Chairs
Metareview:
The paper studies how much context can be pruned when multiple LLM agents share information under a token budget, and whether context should be selected for each receiving agent or shared as one. The reviewers find the problem practical and relevant to multi-agent systems, and they appreciate the careful statistics, including the honest reporting of results. The main initial concerns were:
-The theory is elementary and the novelty over prior work is unclear. -The baselines are weak, and none of the closest methods is compared. -The headline results are uncertain, with a small sample, a single main model, and claims of no loss that the confidence intervals do not support. -The presentation is poor with draft-like elements. -The experimental setup does not resemble a real multi-agent system.
The rebuttal added new experiments to address the reviewers' concerns. Reviewers jkMC and r7t8 found that these address their main empirical concerns and raised their scores. However, both consider the paper still below the acceptance threshold since the theory remains modest, the closest methods are still not compared, and the new results would change the paper substantially and cannot be checked against a revised manuscript.
Recommendation: Reject. The AC agrees that the rebuttal strengthens the work considerably, but the extent of the changes requires a new round of review. The paper is also not recommended for Findings, which two of the three reviewers rated below the acceptance threshold. The authors are encouraged to integrate the new experiments, revise the motivation, compare against the closest prior methods, and polish the manuscript according to the ' recommendations.
Official Review of Submission106 by Reviewer DXj8
Official Reviewby Reviewer DXj827 Oct 2026, 09:48 (modified: 22 Dec 2026, 02:38)Program Chairs, Senior Area Chairs, Area Chairs, Reviewers Submitted, Reviewer DXj8, Authors
Summary:
The paper studies how much inter-agent context can be pruned before task quality degrades, using a MuSiQue-derived proxy where sub-questions become receivers. It makes three claims: (i) a 2.6× token cut yields an uncertain 4.2-point loss (CI −10 to +1), while an oracle reaches 22× with a small gain; (ii) per-receiver allocation beats a single globally-scored seed set by 19.2 points, with a proposition showing the seed-set object loses a factor n (unbounded under saturation); (iii) no value-curve design beats tuned uniform allocation, pointing to relevance estimation as the bottleneck.
Technical Quality: 3. Acceptable
Significance And Relevance: 3. Significant for an AAMAS subfield
Presentation Quality: 3. Acceptable
Review:

1. The headline empirical claim is weak by the authors' own admission: the 2.6× result has a CI spanning both a real loss and no loss, and only the oracle is significant on the larger model. This makes the practical takeaway ("cut ~2.6×") unsupported at the stated confidence.
2. The proxy is a considerable distance from a deployed multi-agent system. Splitting MuSiQue into per-sub-question receivers is defensible for oracle computability, but the paper's framing ("coordination cost grows quadratically") is not tested; no architecture with accumulating/broadcasting history is actually run.
3. The 19.2-point per-receiver vs. seed-set gap is measured against a seed-set baseline that is admittedly a poor fit; a stronger matched-cost baseline (e.g., per-receiver greedy with the same scorer) would make the comparison more convincing.
4. Single-model dominance: the main grid is gemini-3.5-flash-lite only, and the second model replicates only oracle-vs-broadcast. The central allocation claim rests on one model.
5. The claim that "saturation adds no approximation hardness" is left open (Remark 3), which is fine, but the paper's abstract wording ("at no cost in approximability") slightly overstates what is shown.

Rating Proceedings: 6: Marginally above acceptance threshold
Rating Findings: 7: Good paper, accept
Rebuttal by Authors
Rebuttalby Authors ([Quang-Vinh Dang](https://openreview.net/profile?id=~Quang-Vinh_Dang1))21 Nov 2026, 11:38Program Chairs, Senior Area Chairs, Area Chairs, Reviewers Submitted, Authors
Rebuttal:
Thank you. New experiments ([a,b] = 95% cluster CI, Δ in accuracy points):
1. 2.6× headline. Agreed. On 120 new held-out instances (240 receivers) with q=0.3 and k=5 frozen, q=0.3 loses −4.6 [−8.7,−0.4] (p=.062), a small real loss; k=5 gives −7.9 (submitted −8.3). We replace the headline with a stronger scorer. With per-receiver top-3 fixed in advance, an off-the-shelf cross-encoder moves Δ vs. broadcast from −13.8 (lexical) to −1.3 [−5.0,+2.5] at 6.7× fewer tokens. Top-1 (post hoc) gives −0.4 [−4.6,+3.7] at 23.6×; on Llama-3.3-70B it gives −5.8 [−11.7,0.0]. We will write "no detectable loss; up to ~5 (Gemini) / ~12 (Llama) points not excluded". Held-out oracle: +5.0 [+0.4,+9.6], p=.049 (borderline, same sign in all runs).
2. Quadratic growth. Tested; it changed our claim. In 120 MuSiQue chains of 2–4 dependent agents, each fed upstream answers, the baseline forwards the whole accumulating conversation. Cost grows roughly linearly (4964/8325/11188 tokens at 2/3/4 agents); history adds only 11% to the 4th prompt. We will correct the sentence. Allocation findings carry over: oracle +20.8 [+11.7,+29.2] at 13.6× fewer tokens; per-receiver beats one shared set by +20.8 (both p<.001).
3. Matched baseline. Both Table 2 arms use the same lexical scores; per-receiver takes each receiver's top-k, the seed set takes the top-k of summed scores, and the token mismatch favours the seed set (283 vs. 254). With the cross-encoder on both sides, per-receiver top-2 still wins by +7.5 [+3.3,+11.7] (p=.001) at 32% fewer tokens (Llama +9.2, p=.013). At n=16 fused receivers, a seed set with one item per receiver delivers 51% vs. 85% for per-receiver top-1 at 1/18 of the tokens (recall).
4. One model. Llama-3.3-70B, 60 held-out instances: per-receiver vs. seed set +24.2 [+15.8,+32.5], p<.001; oracle +4.2 (n.s.). The held-out Gemini run reproduces +19.2.
5. Wording. Agreed. Corollary 5 shows the multi-receiver coupling adds no loss beyond the single-receiver subproblem, given integer costs and a (1−ε)-oracle at every level, or (1−1/e) for submodular relevance. Saturation hardness (Remark 3) stays open; the abstract will say this.
The OpenReview TL;DR/abstract came from an earlier draft; sorry, we will fix it.
Official Review of Submission106 by Reviewer jkMC
Official Reviewby Reviewer jkMC20 Oct 2026, 17:52 (modified: 22 Dec 2026, 02:38)Program Chairs, Senior Area Chairs, Area Chairs, Reviewers Submitted, Reviewer jkMC, Authors
Summary:
This paper studies how to allocate context to different receivers under a shared token budget in multi-agent LLM systems. It compares shared-context and per-receiver allocation, shows theoretical gaps between them, and formulates the latter as a resource allocation problem. Experiments on MuSiQue treat sub-questions as independent receivers and compare several context selection strategies. The authors find that token reduction may hurt accuracy and that the tested utility-based allocation methods do not consistently outperform a tuned uniform baseline. They suggest that relevance estimation may be a key bottleneck.
Technical Quality: 3. Acceptable
Significance And Relevance: 3. Significant for an AAMAS subfield
Presentation Quality: 2. Poor
Review:
Strengths

1. Sharing context between agents can be expensive. Allocating information under a limited token budget is a useful problem for multi-agent systems.
2. The theoretical examples show the limits of using a shared context set. The experiments also report negative results with confidence intervals and statistical tests, without treating non-significant accuracy losses as evidence of lossless compression.

Weaknesses
Experiments are too far from real Multi-Agent collaboration.
Experiments treat MuSiQue sub-questions as separate receivers. Each receiver makes an independent LLM call, with no communication or collaboration between agents. The theoretical model also assumes that receiver utilities are additive, which may not hold for collaborative tasks.
This is a reasonable setup for studying context allocation, but it does not show whether the findings apply to real multi-agent systems.
The theoretical novelty is limited.
The main separation result shows that sending the same context to receivers with different information needs can be much worse than selecting context for each receiver. This result is reasonable, but also fairly intuitive. The resource allocation formulation is also based on a standard optimization structure.
Prior work such as RCR-Router, has already studied agent-specific context selection under token budgets. The paper does not clearly explain what new capability or theoretical insight it adds beyond such work.
Experiments do not fully support the main conclusions.
2.6× token reduction has an uncertain accuracy cost, while the 22× result relies on an oracle with gold evidence labels. Neither establishes how much context a practical system can safely remove.
In Table 4, none of the three tested utility curves consistently beats the tuned uniform baseline. This shows that the tested methods have limitations, but does not establish that relevance estimation, rather than allocation, is the main bottleneck.
Questions

1. Can you clarify how the findings would apply to multi-agent systems where agents communicate and depend on each other's outputs?
2. Can you explain how the distinguish errors in utility estimation from limitations of the allocation method itself?

Post-rebuttal response
Thank you for the detailed rebuttal and additional experiments. The score-interpolation test, cross-encoder results, and 2–4 agent chain experiments address my main empirical concerns, especially in separating relevance estimation from the allocation rule. I also appreciate the honest clarifications regarding linear cost scaling and the additivity scope of Proposition 4.
Given these improvements, I am raising my Proceedings score from 4 to 5 (keeping Findings at 5). That said, I still think the paper is just below the acceptance bar for now. The theoretical novelty remains modest and the setup is still a QA proxy. In addition, the manuscript needs thorough polishing to integrate the new findings and clean up its draft-like presentation (such as scattered script paths, the STATUS.md note in Table 4, and minor inconsistencies like later calling gemini-embedding-001 "unnamed")
Rating Proceedings: 5: Marginally below acceptance threshold
Rating Findings: 5: Marginally below acceptance threshold
Rebuttal by Authors
Rebuttalby Authors ([Quang-Vinh Dang](https://openreview.net/profile?id=~Quang-Vinh_Dang1))21 Nov 2026, 11:38Program Chairs, Senior Area Chairs, Area Chairs, Reviewers Submitted, Authors
Rebuttal:
Thank you. New experiments ([a,b] = 95% cluster CI, Δ in accuracy points):
Q1 / dependent agents. We ran 120 MuSiQue chains of 2–4 agents. Each agent's question uses the upstream agent's answer, so errors propagate; the baseline forwards the whole accumulating conversation (gemini-3.5-flash-lite, API token counts). The findings transfer:

* Oracle vs. full history: +20.8 [+11.7,+29.2] at 13.6× fewer tokens.
* Per-receiver vs. one shared set: +20.8 (both p<.001).
* Cross-encoder per-receiver: −0.8 [−10.8,+8.3] at 8.3× fewer tokens, +11.7 over lexical (p=.013), but still 21.7 below the oracle (UNKNOWN answers cascade).

Cost grows roughly linearly in agents, not quadratically; we will correct this. On additivity: chains are not additive, but that hurts the shared set more. Under a conjunctive utility, Proposition 1(a)'s instance gives the shared set 0 and per-receiver 1 (unbounded ratio). Proposition 4 does need additivity; we will state this scope.
Q2 / estimation vs. allocation. Tested two ways. (i) Same scores to Algorithm 1 and uniform top-k, interpolated from practical to perfect labels (250 instances, heterogeneous receivers, recall at matched tokens). Algorithm 1 gains +0.9 (lexical), +1.8 (cross-encoder), but +20.0 [+19.1,+21.0] with perfect scores; with homogeneous receivers it gains ≤0. (ii) Same allocation (per-receiver top-3) on 120 new held-out instances: a cross-encoder instead of lexical moves Δ vs. broadcast from −13.8 to −1.3 [−5.0,+2.5]. So the allocator has headroom that only near-perfect estimates unlock. (i) is a recall-level result.
Novelty vs. RCR-Router. RCR-Router selects per-agent memory under a budget without guarantees. We add: (1) a proof that one shared set loses a factor n even on monotone submodular instances, measured at +19 to +24 points across Gemini, Llama-3.3-70B, held-out data and the pipeline; (2) an exact decomposition, so per-receiver allocation inherits single-receiver approximability; (3) evidence that a strong per-agent scorer recovers most of the gap and smarter allocation adds little.
Evidence. With q=0.3 frozen, the held-out loss at 2.6× is −4.6 [−8.7,−0.4]. The oracle needs labels (+5.0, p=.049), but the cross-encoder does not: −1.3 at 6.7× (k fixed in advance), −0.4 [−4.6,+3.7] at 23.6× (top-1, post hoc).
Official Review of Submission106 by Reviewer r7t8
Official Reviewby Reviewer r7t819 Oct 2026, 02:08 (modified: 22 Dec 2026, 02:38)
Date created
Program Chairs, Senior Area Chairs, Area Chairs, Reviewers Submitted, Reviewer r7t8, Authors
Summary:
The paper studies per-receiver context allocation under a shared token budget in multi-agent LLM systems. It shows that a common "seed-set" allocation can lose a factor n relative to per-receiver allocation, notes that standard submodular toolchains do not apply, and decomposes the per-receiver problem into a budget-coupled DP. Experiments on MuSiQue, with sub-questions treated as receivers, find that per-receiver allocation beats the seed set by 19.2 points and that no allocation algorithm beats tuned uniform top-k. The authors conclude that relevance estimation is the bottleneck.
Technical Quality: 2. Flawed
Significance And Relevance: 2. Some significance for an AAMAS subfield
Presentation Quality: 2. Poor
Review:
The question is practical and the statistics are handled carefully, but the contributions are thin.
The theory is shallow. Prop. 1 assigns each of n receivers a distinct needed item and forces all receivers to share one set, so the factor-n loss is immediate. Prop. 2 is Knapsack, Prop. 3 only says an unrestricted set-function class contains non-submodular functions, and Prop. 4 is the standard separable resource-allocation DP. The influence-maximization framing is a straw man: no IM work claims to apply to direct transmission without diffusion.
The experiments are not a multi-agent system. The "agents" are independent single-shot calls to answer MuSiQue sub-questions. There is no interaction, no accumulated history and no quadratic growth, which is the regime that motivates the paper.
The baselines are weak. The headline 19.2-point gain compares two poor policies: uniform k=3 is 20 points below broadcast and the seed set is 39 points below it. None of the cited methods (RCR-Router, AgentPrune, KVComm) or a standard reranker is compared.
The evidence is weak. There are only 60 instances on the primary grid. The oracle gain is not significant there (p = 0.14), and the 2.6x reduction has a CI of [-10, +1] points. The "tuned" uniform baseline was not tuned on a held-out split. Both models are small Gemini flash-lite variants.
The bottleneck claim is under-tested. One lexical and one dense scorer cannot establish that relevance estimation is the bottleneck. A cross-encoder or LLM-based relevance judge is the obvious missing test. There are inconsistencies. The OpenReview TL;DR says "no accuracy cost," which contradicts the paper's own Table 2. The Table 4 caption states that the code behind the earlier version "no longer exists," which raises a reproducibility concern.
The writing is overly defensive and hedged, which makes the argument hard to follow. Section 4 can be cut substantially.
Post-rebuttal response. I thank the authors for the new experiments. The multi-agent pipelines, cross-encoder baselines and held-out replication address my main empirical concerns, and the bottleneck claim is now better supported. The theory remains elementary, and RCR-Router, AgentPrune and KVComm are still not compared. The new results would change the paper substantially and cannot be checked against a revised manuscript. I raise my proceedings score to 5.
Rating Proceedings: 5: Marginally below acceptance threshold
Rating Findings: 4: Ok but not good enough - rejection
Rebuttal by Authors
Rebuttalby Authors ([Quang-Vinh Dang](https://openreview.net/profile?id=~Quang-Vinh_Dang1))21 Nov 2026, 11:39Program Chairs, Senior Area Chairs, Area Chairs, Reviewers Submitted, Authors
Rebuttal:
Thank you. New experiments ([a,b] = 95% cluster CI, Δ in accuracy points):
Theory. Accepted as elementary; Proposition 3 becomes a remark and the IM framing is dropped (one shared set vs. per-receiver sets). The comparison now replicates: +19.2 held-out, +24.2 on Llama-3.3-70B, +20.8 in a dependent pipeline, +7.5 with a cross-encoder on both sides.
Multi-agent system. Added: 120 MuSiQue chains of 2–4 agents, each fed upstream answers, against a baseline forwarding the whole accumulating conversation. Oracle +20.8 [+11.7,+29.2] at 13.6× fewer tokens; per-receiver vs. one shared set +20.8 (both p<.001); cross-encoder per-receiver −0.8 [−10.8,+8.3] at 8.3× fewer. Cost grows ~linearly in agents, not quadratically; we will fix that sentence.
Baselines. With a cross-encoder, per-receiver top-3 (k fixed in advance) is −1.3 [−5.0,+2.5] vs. broadcast at 6.7× fewer tokens; top-1 (post hoc) is −0.4 at 23.6×. It beats the cross-encoder seed set by +7.5 (p=.001) at 32% fewer tokens. We did not run RCR-Router, AgentPrune or KVComm. Our arm is an RCR-style per-agent router, not a reimplementation. Pruning messages (keep only referenced answers) saves just 2.3% of tokens in the pipeline because documents dominate. KVComm changes the medium and is complementary.
Evidence.

* 120 new held-out instances (240 receivers), k=5 and q=0.3 frozen: −7.9 and −4.6 (submitted −8.3, −4.2).
* Oracle +5.0 [+0.4,+9.6], p=.049 (borderline, same sign in every run); +20.8 in the pipeline.
* Llama-3.3-70B: per-receiver vs. seed set +24.2, p<.001.

Bottleneck. Cross-encoders rank the gold paragraph first for 91%/80% of receivers (lexical 58%), and the same allocation improves from −13.8 to −1.3. Given identical scores interpolated to perfect labels, Algorithm 1 beats uniform by +20.0 recall points only with perfect scores (+1–2 with real ones). An LLM judge was blocked by API quota; we will add it.
Inconsistencies. The TL;DR/abstract came from an earlier draft; sorry, we will fix it. Table 4: before submission, an earlier draft's table could not be reproduced, so we rebuilt it with `value_curves_check.py` (in the supplement; all submitted numbers regenerate). One cell changed (captured-mass, plain: tie→loss). The caption disclosed this; we will add a clearer provenance note.
Writing. Agreed; Section 4 will be cut and de-hedged.
