# Theory additions for the IJCAI version (working notes)

Answers "Props 1–4 are elementary" (r7t8, jkMC, meta-review). Every
statement is checked in `code/theory_v2_check.py`. Working notes, not
manuscript text.

Notation: n receivers, items f with cost c_f, budget B, b̄ = B/n.

## T1. Shared set vs per-receiver sets, with cached-prefix billing

Unit value, additive. Item f is needed by d_f >= 1 receivers. A shared
item is sent to all n receivers; the first copy is billed in full, each
repeat at a fraction g in [0,1] (g = 1: no caching; g -> 0: free repeats).

- Sharing f costs c_f (1 + (n-1) g). Sending it privately costs c_f d_f.
- **Break-even demand** d* = 1 + (n-1) g. Without saturation, an optimal
  way of serving all d_f needs shares f iff d_f >= d*.
- Equal costs c, per-receiver budget B = m c d* with m d* integer and
  sum_f d_f >= m d*: private delivery serves m d* needs; the best shared set
  of m items serves the m largest demands, at most m d_max. So
      OPT_private / OPT_shared >= d* / d_max.
  With g = 1, d_max = 1 this is Proposition 1(a)'s factor n. The loss
  depends on demand overlap and cache price, not on n alone.
- With distraction penalty l per irrelevant item, sharing f changes utility
  by -l (n - d_f): break-even demand rises. For a token price p it is
      p c_f (d_f - d*) >= l (n - d_f).

Caveat: a provider caches prefixes, so shared items must come first and in
the same order. Partial service (sending to only some needers) is covered
only through the private option.

## T2. What personalised budgets can gain

Scores s are observed. m_i(b) = E[u_i(selection of size b) | s], for any fixed
within-receiver selection rule. Assume every m_i is concave and
nondecreasing. G, g: largest and smallest of the (right) slopes m_i'(b̄).

**Claim.** For every split (b_i) with sum b_i <= B:
    sum_i m_i(b_i) - sum_i m_i(b̄)  <=  (1 - 1/n) B (G - g),
and the bound is attained.

Proof. d_i = b_i - b̄; concavity gives a gain <= sum g_i d_i. Let P, N be the
positive and negative parts of d; P <= N. If P > 0 at most n-1 receivers lose,
each at most b̄, so P <= N <= (n-1) b̄. As g >= 0,
sum g_i d_i <= G P - g N <= (G-g) P <= (G-g)(n-1) b̄ = (1-1/n) B (G-g).
Attained by linear curves, one of slope G and n-1 of slope g, moving
everything to the first. (Subgradients: any choice at b̄ is valid; the
bound uses whichever is chosen.)

Consequences:
- If the scores do not separate the receivers (equal posterior curves), G = g
  and no allocation rule beats uniform, however good the optimiser.
- What matters is how well scores predict *differences in marginal value*, not
  ranking accuracy. This matches the interpolation experiment: correct rankings
  at alpha = 0.75 gain little, perfect scores gain 20 points.

Non-concave curves (complementary items): replace m_i by its concave envelope
M_i. The bound gains the term sum_i (M_i(b̄) - m_i(b̄)), with G, g the
envelope slopes. This term is the part of the gain that comes from
complementarity.

## T3. Plug-in error

Allocating with estimates w_i in place of v_i loses at most
2 sum_i max_b |w_i(b) - v_i(b)|. Standard; supports T2, not claimed as new.

## T4. Edge pruning vs item selection

Agent j holds shard F_j. Edge pruning chooses which whole shards to deliver.
With one needed item per receiver, unit-cost items and shards of size s, any
edge rule that serves a receiver from another agent's shard delivers >= s
items; item selection delivers 1. The factor is the shard size even for an
oracle edge rule. Immediate; its role is to say what the AgentPrune
comparison can and cannot show.

## Open before use

- Literature check for T1 (cache-aware context sharing) and T2 (value of
  information / personalised budgets). Neither is claimed new until done.
- These results were derived with AI assistance: IJCAI requires labelling
  them where they appear and listing them in the Use of AI statement. The
  author must check each proof.
