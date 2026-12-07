# Plan: OR Spectrum special issue "Data-Driven Optimization" (deadline 2026-12-31)

The call is in `../pickcast/CFP.md`. Fit assessment: 2026-12-07, by a read-only review of the
47-page manuscript.

## Fit as the paper stands: weak to medium

**Strong**
- Stochasticity and the value of information.

**Medium**
- Data-steered search: screens prune the stochastic search.
- Prediction inside the OR model: posterior savings.

**Weak**
- The practical problem fades by the third paragraph of the introduction.
- Real data are supplementary. The main panel uses Gehring–Homberger VRPTW tours with modelled
  pickups.
- In the LaDe audit, standby vehicles, speeds and demand are assumed.
- There is no data-to-decision pipeline.

**Structure.** The main text is about 13 pages. The 30-page appendix reads as stacked result notes.

## Must (about 28–38 h)

1. **Retitle, and rewrite the abstract and introduction** around the practical problem. Proposed
   title: *When does an early parcel pickup pay? Screening standby dispatch from appointment logs in
   last-mile collection.*
2. **Cut the main text to about 25 pages.** Benders, MILP, rank hardness, sparse rank and treewidth
   move to an online supplement. Keep Prop. 1, the price-envelope screen with its sharp bound, the
   NP-hardness statement, and the two evidence panels.
3. **Make LaDe the lead evidence.** Use the Jilin audit, plus a second city (Yantai or Shanghai)
   and the screen rate on appointments. The Gehring–Homberger panel becomes robustness.
4. **Add a "data to decision" section.** It shows how appointment windows, GPS fixes and pending
   tasks give the menus, eligibility and score laws. It states the assumptions (standby response,
   costs) and adds a sensitivity analysis on them.
5. **Formatting.** Move to the OR Spectrum (Springer) template. Add a structured abstract if the
   guidelines require one; they could not be fetched, so the author must paste them. Smooth the
   joins between the `\input` pieces.
6. **Citations.** Write `VERIFY_CITATIONS.md`. Check the 2026 arXiv entries (tan2026,
   ahmadian2026independent, sixta2026crn) and farhadi2022. Add 6–10 data-driven OR references.

## Should

7. One running example. Section flow: problem, screen, search, evidence.
8. A notation table, and a practitioner decision rule.
9. A fit query email to the guest editors.
10. Disclosure of the shared City plan cache and the pinned LaDe commit. A text-overlap check
    against TEMPO.

## Constraints

- **LaDe links nothing between files.** Pickup and delivery ids are independent (see
  `../pickcast/PROJECT.md` §11). No claim may rely on linking a pickup to a delivery.
- **Side notes stay out of the claims.** Results only in the side notes (Citi Bike in EVIDENCE.md,
  BENCHMARK.md, FLEET_BATCHES, ROUTE_MENUS, TWO_EPOCH) are not claimed unless they are added to the
  paper with their reproduction.
- **No pdflatex in this container.** Install TeX Live before compiling.
