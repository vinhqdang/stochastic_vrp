# OR Spectrum decision — desk rejection (received by the author, recorded 2026-12-18 GMT+7)

Special issue *Data-Driven Optimization*, submitted 2026-12-13. Not sent out for review.
Decision letter from Marie Schmidt (Editor-in-Chief), verbatim:

> Dear dr Dang,
>
> comments on your work have now been received. You will see that they are advising against
> publication of your work. Therefore I must reject it.
>
> [...]
>
> COMMENTS TO THE AUTHOR:
>
> Thank you for submitting your manuscript to our special issue. Because of the strong
> competition, I decided against sending your paper out for review. There are two main
> reasons: problem and literature:
>
> Problem: The author considers a problem of pickup routing where pickup volumes are
> uncertain. Thus, when we visit a location, we gain knowledge in the likelihood that we can
> finish the collection route successfully. Else, additional vehicle are sent that are
> idling. The decision problem only focuses on the first visit, not on a sequence, dynamic
> updates of routes, or potential recourse actions. This is too narrow. Also, I am not sure
> that the idea of idling backup collection vehicles is realistic.
>
> Literature: Some literature is presented but not discussed sufficiently. Especially the
> ample work by Justin Goodson on dynamic routing with stochastic demand is ignored. What is
> also missing is a comparison of decisions made by such approaches from the literature to
> the presented idea. I am also missing literature on dynamic information collection.
>
> In essence, the work is interesting, I like questions like "which should be our first
> stop?" or "what is more important, current cost or information gain?", but the addressed
> question is too small for OR Spectrum.

## Reading

1. **Scope too narrow** — only the first visit is chosen; no sequence, no dynamic re-routing,
   no recourse beyond the standby dispatch.
2. **Standby vehicles** — the editor doubts that idle backup collection vehicles are realistic.
3. **Literature** — Goodson's dynamic routing with stochastic demand (rollout, restocking,
   e.g. Goodson, Ohlmann & Thomas 2013; Goodson, Thomas & Ohlmann 2016/2017; Ulmer et al.)
   not engaged; no decision-level comparison with such policies; no literature on dynamic
   information collection (value of information / optimal learning, e.g. Powell & Ryzhov).
4. Positive: the question "which first stop / current cost vs information gain" is liked.

Not a fit decision only: points 1 and 3 are substantive and apply to any OR venue.
