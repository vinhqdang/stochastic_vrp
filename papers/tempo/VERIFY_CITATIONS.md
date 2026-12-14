# Citations to verify before submission

Per `CLAUDE.md`'s citation policy, entries below are cited in
`main.tex`/`references.bib` from memory or from a secondary source and
should be checked against the primary source before submission.

- **Gmira, Glize, Hoenig & Rousseau (2021), rolling-horizon dynamic
  routing heuristic** (`gmira2021rollingopt`). We only have the
  author/year attribution as it appears in Chen, Imdahl, Lai & Van
  Woensel (2025)'s own reference list (the DGTA-RL paper's rolling-opt
  baseline). The title, venue, and DOI in `references.bib` are
  placeholders (title paraphrased from the codebase docstring) — locate
  the primary source and replace before submission, or drop the direct
  citation and cite only via Chen et al. (2025) if it cannot be found.
- **Ramdas, Grünwald, Vovk & Shafer (2023), "Game-Theoretic Statistics
  and Safe Anytime-Valid Inference," Statistical Science 38(4):576–601,
  DOI 10.1214/23-STS894** (`ramdas2023safi`). Volume/issue/page range
  and DOI recalled from training knowledge, not verified against the
  journal record — confirm against the published version.
- **Waudby-Smith & Ramdas (2024), "Estimating means of bounded random
  variables by betting," Journal of the Royal Statistical Society
  Series B 86(1):1–27, DOI 10.1093/jrsssb/qkad009**
  (`waudbysmithramdas2024`). Same caveat: volume/page range recalled
  from training knowledge, not verified against the journal record.

All other citations in `references.bib` (Ville 1939, Page 1954, Gama et
al. 2014, Adams & MacKay 2007, Shafer 2021, Vovk & Wang 2021, Shin,
Ramdas & Rinaldo 2024, He et al. 2026, Chen et al. 2025, Merchán et al.
2024, Dethloff 2001, Salhi & Nagy 1999) carry DOIs already used
elsewhere in this repository or independently cross-checked during
this session and are not flagged here.

## TEMPO (direction 1) bibliography, `tempo.bib` (November 2026)

Built only from entries verified in `reviews/reference_audit.md` and
`reviews/reference_audit2.md`. Checked on 27 November 2026 against
OpenAlex:
- kakade2002approx: pages 267-274 (OpenAlex; no DOI exists for ICML
  2002). Publisher/address omitted.
- efron1973stein: pages 117-130 confirmed.
- Given names: corrected ak2007paired (Aykagan Ak, not "Arda") and
  zhu2014paired (Lin Zhu, not "Lei"); ghosal2020dro expanded to full
  names; goodson2013rollout, audibert2007fast, secomandi2009reopt
  confirmed.
- Still open: dang2026baton (accepted at Computers & OR); add volume and
  DOI when issued.
The TRSC bibliography (`references.bib`) had one non-existent reference
and wrong author names in two others; it must not be reused.

## Courier-data references (added 2026-12-14, TRIP manuscript)
- wang2025meituan: verified on Crossref (DOI 10.2139/ssrn.5696423, SSRN preprint, six
  authors as listed). The Meituan GitHub README names this paper as the companion PDF and
  requires the acknowledgement "This research was supported by data provided by Meituan."
  (licence CC BY-NC 4.0, no redistribution). Update if a journal version appears.
- zhang2025deciphering: verified on arXiv (2507.11584, v2 3 Sep 2026, Zhang and Xiao,
  CC BY 4.0, data descriptor, no journal reference).
- The Figshare record of the Ele.me data (doi 10.6084/m9.figshare.29314796.v1) could not be
  opened (HTTP 403); its title, authors and licence are not confirmed, so it is not cited
  separately. The arXiv descriptor gives the CC BY 4.0 licence.
- dang2026baton: published, C&OR 197 (2027) 107752, doi 10.1016/j.cor.2026.107752 (done).
