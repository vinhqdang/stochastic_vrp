# Information sheet (JAAMAS)

**Title:** Shared or per-receiver context? Token-budgeted information sharing in teams of language-model agents
**Author:** Quang-Vinh Dang, British University Vietnam, Hung Yen, Vietnam (vinh.dq4@buv.edu.vn, ORCID 0000-0002-3877-8024)

**1. What is the main claim of the paper, and why is it an important contribution to the agents and multi-agent systems literature?**

A team of language-model agents pays for every token each agent reads. The designer should first decide *whether context is selected separately for each receiver*, and only then whether receivers get different budgets. The paper states when each decision can pay. Sharing an item with all n agents can pay only if at least 1+(n−1)γ of them need it, where γ is the relative price of a repeated copy. Personalised budgets can gain no more than the relevance scores separate the agents' marginal values. The question of when a message is worth its cost is central to work on team communication. Current agent teams change the cost side, since the receiver pays per token and repeats are discounted, and existing methods for such teams offer no analysis of when they should help.

**2. What is the evidence? Be precise.**

- *Proofs.* The break-even rule and a lower bound on the loss of the best shared set (Proposition 1); reduction of the optimal mix of shared and private items to a multiple-choice knapsack problem with a pseudo-polynomial algorithm (Proposition 2); a tight upper bound on the gain of personalised budgets (Theorem 3).
- *Experiments with an analysis plan fixed before the evaluation data were used.* Twelve policies in the dependent and eleven in the independent setting, three language models, 91 instances with independent agents and 120 with dependent agents, 21,126 agent calls. On the main model, two paragraphs selected per agent beat a shared set of three, chosen by summed re-ranker score, by 5.5 points (95% interval 2.2 to 9.3, corrected p = 0.016) and were within a 5-point margin of sending everything at about one eighth of the tokens. A second model confirmed the first result (4.9 points) but not the margin; on the third the first difference (2.7 points) was not significant. The result for independent agents depends on the scoring rule: with exact match it is not significant on any model. On a small 3B model, used for a comparison with key–value sharing, it reversed. With dependent agents the difference to the shared set was 17.5 to 24.2 points (secondary analysis) and held under every scoring rule.
- *Negative results that are part of the claim.* No detectable difference on the main model between our selector and a reimplemented router or edge choice per question. Personalised budgets gained at most about one point of recall on the natural tasks and under two points on tasks built to have unequal needs.

**3. Which papers by other authors make the most closely related contributions, and how does this paper relate to them?**

- D. V. Pynadath, M. Tambe, The communicative multiagent team decision problem, *Journal of Artificial Intelligence Research* 16 (2002) 389–423; R. Becker, A. Carlin, V. Lesser, S. Zilberstein, Analyzing myopic approaches for multi-agent communication, *Computational Intelligence* 25 (2009) 31–50. They weigh the value of a message against its cost. We keep the principle and analyse a cost paid per receiver and per token, with discounted repeats and a team budget.
- C. Zhu, M. Dastani, S. Wang, A survey of multi-agent deep reinforcement learning with communication, *Autonomous Agents and Multi-Agent Systems* 38 (2024) 4. Learned decisions about whom to address and what to send; no token budget.
- J. Liu et al., RCR-Router, arXiv:2508.04903. The closest method: token-budgeted routing for each agent. We reimplement its selection rule as a baseline and analyse when such routing is worthwhile.
- G. Zhang et al., Cut the Crap (AgentPrune), arXiv:2410.02506. Prunes edges of the communication graph; we analyse the difference between choosing edges and choosing items, and test edge selection rules (not AgentPrune itself).
- X. Shi et al., KVComm, ICLR 2026. Shares key–value pairs instead of text; compared in Section 7.8.

**4. Has any part of the paper been published or submitted elsewhere?**

No part has been published, and it is not under consideration elsewhere. An earlier and substantially different version was submitted to AAMAS 2027 and not accepted. The preregistered experiments, Propositions 1 and 2 and Theorem 3 in their present form, the key–value comparison and the text are new. Table 7 (team size) and the earlier exploratory experiment described in Section 7.7 were first reported in the author response for that submission, which is not published.
