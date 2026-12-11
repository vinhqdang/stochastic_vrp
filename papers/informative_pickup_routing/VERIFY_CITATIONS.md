# Citation verification (OR Spectrum submission)

Checked 2026-12-07 against Crossref (`https://api.crossref.org/works/<doi>`: title, authors, venue, volume,
pages, year) and, for preprints, the arXiv API. "Verified" means the DOI resolves and the metadata in
`submission_orsp/references.bib` matches. The reference list of the submission contains only published or
accepted works (OR Spectrum guideline); preprints are cited in the text only.

## Entries already in the working manuscript

| Key | DOI / id | Result |
| --- | --- | --- |
| erera2009 | 10.1002/net.20338 | Verified (Networks 54(4):270-283) |
| florio2023 | 10.1016/j.ejor.2022.10.045 | Verified (full title includes "and elementary branch-price-and-cut") |
| florio2022 | 10.1287/trsc.2022.1129 | Verified |
| tan2026 | 10.1287/ijoc.2024.0893 | **Flagged, kept.** Crossref shows the journal article published online 2026-05-27 (INFORMS J. Computing), no volume or pages yet. Cited as published; update volume and pages at proof stage. |
| singla2018 | 10.1137/1.9781611975031.161 | Verified (SODA 2018, pp. 2523-2532) |
| brown2010 | 10.1287/opre.1090.0796 | Verified |
| ruschendorf2017 | 10.1007/978-3-319-64221-5_12 | Verified |
| edmonds1971 | 10.1007/BF01584082 | Verified |
| glover1967 | 10.1002/nav.3800140304 | Verified |
| goel2006 | 10.1007/s10107-006-0715-7 | Verified |
| vanslyke1969 | 10.1137/0117061 | Verified |
| shapley1971 | 10.1007/BF01753437 | Verified |
| homberger2005 | 10.1016/j.ejor.2004.01.027 | Verified |
| gimenez2006bicircular | 10.1017/S0963548305007327 | Verified |
| maua2012limited | 10.1613/jair.3625 | Verified |
| feng2024pricing | 10.1287/opre.2022.2398 | Verified |
| glasserman1992crn | 10.1287/mnsc.38.6.884 | Verified |
| tchen1980marginals | 10.1214/aop/1176994668 | Verified |
| kleywegt2002saa | 10.1137/S1052623499363220 | Verified |
| vondrak2008 | 10.1145/1374376.1374389 | Verified but **not cited anywhere**; dropped from the submission bib. |
| farhadi2022generalized | arXiv:2205.14717 | **Flagged, replaced.** The working bib cited the arXiv version. The same authors and title were published at AAAI 2022 (36(9):10008-10015, DOI 10.1609/aaai.v36i9.21239, Crossref-verified); the arXiv abstract confirms that vertices and edges are both realised independently, which is the context in which it is cited. The submission cites the AAAI version. Author should skim the AAAI version to confirm that no claim changed. |
| ahmadian2026independent | arXiv:2609.27161 | **Flagged, removed from the reference list.** arXiv API: Ahmadian, Cohen, Roghani, first posted 2026-09-22; title and authors match. No published version found, so it is mentioned in the text of Online Resource 1 only as "arXiv:2609.27161". |
| sixta2026crn | arXiv:2611.01787 | **Flagged, removed from the reference list.** arXiv API: Sixta and Rosenthal, first posted 2026-11-01; authors match; the arXiv title is "Common random number simulation as the optimal coordinatewise coupling for iterated random functions". No published version; mentioned in the main text only, as "(Sixta and Rosenthal, arXiv:2611.01787)", and not in `references.bib`. The argument of the paper does not depend on it (Glasserman and Yao 1992 and Tchen 1980 carry it). |
| wu2025 | arXiv:2306.10675v3 | **Replaced.** The data paper is published: Wu et al., KDD 2024, pp. 5991-6002, DOI 10.1145/3637528.3671548 (Crossref-verified). The published title is "LaDe: The First Comprehensive Last-mile **Express** Dataset from Industry" (arXiv: "Delivery"). The submission cites the KDD paper (`wu2024`) plus a dataset entry. |
| pyvrp_vrptw_archive | github.com/PyVRP/Instances, commit 7474b068a8effa7f39448b241314b615c9271525 | Software/data archive, not a publication; kept as a data citation with the full commit hash (taken from `run_external_vrptw.py`). |
| lade_hf (new) | huggingface.co/datasets/Cainiao-AI/LaDe, commit be2cec02775cafc8d52230303f32134382bcc50b | Data citation. Commit and SHA-256 of the Jilin file come from `run_lade_replay.py` and `../pickcast/PROJECT.md`. **Not verified:** whether the Hugging Face repository has a DOI, and its licence terms. Author to check both before submission (the guidelines ask for persistent identifiers). Year is set to 2026 (access year). |

Still uncited and not in the submission bib: `sixta2026crn`, `ahmadian2026independent`, `vondrak2008`, `wu2025`.

## References added for the special-issue framing (all Crossref-verified)

| Key | DOI | Used for |
| --- | --- | --- |
| bertsimas2020 | 10.1287/mnsc.2018.3253 | Bertsimas and Kallus, "From predictive to prescriptive analytics", Management Science 66(3):1025-1044; predictions inside decisions |
| elmachtoub2022 | 10.1287/mnsc.2020.3922 | Elmachtoub and Grigas, "Smart predict, then optimize", Management Science 68(1):9-26 |
| sadana2025 | 10.1016/j.ejor.2024.03.020 | Sadana et al., survey of contextual optimisation, EJOR 320(2):271-289 |
| ulmer2020 | 10.1016/j.ejtl.2020.100008 | Ulmer, Goodson, Mattfeld, Thomas, modelling stochastic dynamic VRPs, EURO J. Transp. Logist. 9(2):100008 |
| soeffker2022 | 10.1016/j.ejor.2021.07.014 | Soeffker, Ulmer, Mattfeld, review of stochastic dynamic VRP and prescriptive analytics, EJOR 298(3):801-820 |
| voccia2019 | 10.1287/trsc.2016.0732 | Voccia, Campbell, Thomas, same-day delivery, Transportation Science 53(1):167-184 |
| klapp2018 | 10.1016/j.ejor.2018.05.032 | Klapp, Erera, Toriello, dynamic dispatch waves, EJOR 271(2):519-534 |
| berbeglia2010 | 10.1016/j.ejor.2009.04.024 | Berbeglia, Cordeau, Laporte, dynamic pickup and delivery problems, EJOR 202(1):8-15 |
| pillac2013 | 10.1016/j.ejor.2012.08.015 | Pillac et al., review of dynamic VRPs, EJOR 225(1):1-11 |

Verification covers existence and bibliographic data only. The related-work sentences cite these works at the
level of their titles and topics (surveys, same-day delivery, predictions inside decisions); none of their
specific results is used. Several DOIs guessed from memory during the search were wrong and are not used
(a wrong DOI returned an unrelated paper), so every DOI above was fetched from Crossref and read back.

## Open points for the author

- Value-of-information-in-routing literature: two Crossref searches found no clear match, so no such
  reference was added. If the author knows specific papers, add them with DOIs.
- Confirm the licence of the LaDe dataset and whether it has a DOI (see `lade_hf`).
- `tan2026` volume and pages at proof stage.

## Round-2 literature candidates (2026-12-08)

Response to the literature section of `reviews/internal_review_2026-12-07.md`. Each record was fetched from
`api.crossref.org/works/<DOI>` and the authors, title, journal, year, volume, issue and pages were read back from the
response (the DOI was first found by a bibliographic Crossref query, then fetched directly). BibTeX is in
`submission_orsp/refs_candidates.bib` (since merged into `references.bib` and the file removed from the package, 2026-12-09). Verification covers existence
and bibliographic data only; the relation sentences cite each work at the level of its title and topic.

| Key | Reference | DOI | Relation to this paper |
| --- | --- | --- | --- |
| dror1989 | M. Dror, G. Laporte, P. Trudeau, "Vehicle Routing with Stochastic Demands: Properties and Solution Frameworks", Transportation Science 23(3):166-176, 1989 | 10.1287/trsc.23.3.166 | Foundational chance-constrained and recourse formulations for stochastic-demand VRP; the planning-side ancestor of the capacity gates behind the plan being screened. |
| yang2000 | W.-H. Yang, K. Mathur, R. H. Ballou, "Stochastic Vehicle Routing Problem with Restocking", Transportation Science 34(1):99-112, 2000 | 10.1287/trsc.34.1.99.12278 | A-priori routes with depot restocking when capacity fails; the classical recourse that standby dispatch replaces by a handoff to a second vehicle. |
| secomandi2000 | N. Secomandi, "Comparing neuro-dynamic programming algorithms for the vehicle routing problem with stochastic demands", Computers & Operations Research 27(11-12):1201-1225, 2000 | 10.1016/s0305-0548(99)00146-x | Learned (approximate DP) recourse policy for stochastic demands, the dynamic-programming counterpart of the online handoff rule used downstream of the pickup-first choice. |
| secomandi2009 | N. Secomandi, F. Margot, "Reoptimization Approaches for the Vehicle-Routing Problem with Stochastic Demands", Operations Research 57(1):214-230, 2009 | 10.1287/opre.1080.0520 | Partial-reoptimisation policies with restocking and a value comparison against a-priori plans; closest published analogue of measuring what online recourse adds over the static plan. |
| bertazzi2018 | L. Bertazzi, N. Secomandi, "Faster rollout search for the vehicle routing problem with stochastic demands and restocking", European Journal of Operational Research 270(2):487-497, 2018 | 10.1016/j.ejor.2018.03.034 | Rollout over restocking policies; a cheap lookahead benchmark for the screen versus full re-solving. |
| bent2004 | R. W. Bent, P. Van Hentenryck, "Scenario-Based Planning for Partially Dynamic Vehicle Routing with Stochastic Customers", Operations Research 52(6):977-987, 2004 | 10.1287/opre.1040.0124 | Multiple-scenario-approach for stochastic customers; the sampling idea behind evaluating a first-visit choice on sampled futures. |
| birge1982 | J. R. Birge, "The value of the stochastic solution in stochastic linear programs with fixed recourse", Mathematical Programming 24(1):314-325, 1982 | 10.1007/bf01585113 | Source of the value of the stochastic solution (VSS) and its bounds; the framework for the paper's "value of information" quantities (cost of ignoring uncertainty). Linear programs, not routing. |
| archetti2016 | C. Archetti, M. Savelsbergh, M. G. Speranza, "The Vehicle Routing Problem with Occasional Drivers", European Journal of Operational Research 254(2):472-480, 2016 | 10.1016/j.ejor.2016.03.049 | Supplementary flexible-capacity vehicles with a per-use price beside the regular fleet; related to the standby vehicle and its price schedule. |
| arslan2019 | A. M. Arslan, N. Agatz, L. Kroon, R. Zuidwijk, "Crowdsourced Delivery - A Dynamic Pickup and Delivery Problem with Ad Hoc Drivers", Transportation Science 53(1):222-235, 2019 | 10.1287/trsc.2017.0803 | Ad hoc drivers taking over tasks dynamically (handoff-like use of backup capacity), with a rolling-horizon matching policy. |
| dethloff2001 | J. Dethloff, "Vehicle routing and reverse logistics: the vehicle routing problem with simultaneous delivery and pick-up", OR Spektrum 23(1):79-96, 2001 | 10.1007/pl00013346 | Defines VRPSPD and the benchmark instances used here; in the target journal. |
| mitrovic2004 | S. Mitrovic-Minic, R. Krishnamurti, G. Laporte, "Double-horizon based heuristics for the dynamic pickup and delivery problem with time windows", Transportation Research Part B 38(8):669-685, 2004 | 10.1016/j.trb.2003.09.001 | Dynamic pickup-and-delivery with requests revealed over time; contrast with this paper where the pickup amounts are uncertain, not the request set. |
| ulmer2019adp | M. W. Ulmer, J. C. Goodson, D. C. Mattfeld, M. Hennig, "Offline-Online Approximate Dynamic Programming for Dynamic Vehicle Routing with Stochastic Requests", Transportation Science 53(1):185-202, 2019 | 10.1287/trsc.2017.0767 | Offline value approximation used online for stochastic requests; same offline-learning/online-decision split as the screen plus recourse. |

Names with accents (Mitrovic-Minic, Francois Margot) are stored as Unicode, as returned by Crossref; convert to
`{\'c}`, `{\v{s}}`, `{\c{c}}` if the build is not UTF-8.

### Not verified / rejected

- Value of information (VOI/EVPI/VSS) specifically for routing: three Crossref queries (including "value of the stochastic
  solution vehicle routing") returned no matching paper, so none is added. Birge (1982) is the only VSS source and is
  LP-based; the paper must say so.
- Gendreau, Laporte, Seguin, "Stochastic vehicle routing", EJOR 88(1):3-12, 1996 (10.1016/0377-2217(95)00050-x) and the
  Operations Research 44(3):469-477 tabu paper (10.1287/opre.44.3.469) exist on Crossref and are real; omitted only to
  stay within 12, not rejected.
- Thomas and White, "Anticipatory route selection", Transportation Science 38(4):473-487, 2004 (10.1287/trsc.1030.0071),
  and Ghiani et al., Transp. Res. Part E 45(1):96-106, 2009 (10.1016/j.tre.2008.08.003): exist, weaker fit; not added.
- Archetti, Guerriero, Macrina, "The online vehicle routing problem with occasional drivers", C&OR 127:105144, 2021
  (10.1016/j.cor.2020.105144): exists, optional online follow-up.
- A standby/backup-vehicle paper by name: none located on Crossref with confidence; occasional-driver papers above are
  the nearest verified work.

## Round-3 addition (2026-12-09)

| Key | Reference | DOI | Status |
| --- | --- | --- | --- |
| lorentz1953 | G. G. Lorentz, "An Inequality for Rearrangements", American Mathematical Monthly 60(3):176-179, 1953 | 10.2307/2307574 | Bibliographic data as supplied with the revision instructions; not re-fetched from Crossref. Cited in Online Resource S4 (rearrangement step) together with Tchen 1980 (`tchen1980marginals`). |

## Round-6 additions (2026-12-11)

| Key | Reference | DOI | Status |
| --- | --- | --- | --- |
| holm1979 | S. Holm, "A simple sequentially rejective multiple test procedure", Scandinavian Journal of Statistics 6(2):65-70, 1979 | none (JSTOR 4615733) | Bibliographic data as supplied (volume, issue, pages, JSTOR number); title from the journal's own record; no DOI exists, so no Crossref check. |
| cameron2008 | A. C. Cameron, J. B. Gelbach, D. L. Miller, "Bootstrap-based improvements for inference with clustered errors", Review of Economics and Statistics 90(3):414-427, 2008 | 10.1162/rest.90.3.414 | Verified against Crossref (title, journal, volume, issue, pages, authors). |
| mak1999 | W.-K. Mak, D. P. Morton, R. K. Wood, "Monte Carlo bounding techniques for determining solution quality in stochastic programs", Operations Research Letters 24(1-2):47-56, 1999 | 10.1016/S0167-6377(98)00054-6 | Verified against Crossref (title, journal, volume, issue, pages, authors). |

Not cited, bibliographic data not confirmed from any bib file in the repository (no entry found by grep) and not fetched:
Escudero et al., TOP 15:109-130, 2007 (authors and title to be confirmed); Maggioni and Wallace, Annals of Operations Research 200:5-19, 2012 (title to be confirmed). Both are named in internal review 6 (S6) as candidates for value-of-stochastic-solution bounds; add only after a Crossref check.
