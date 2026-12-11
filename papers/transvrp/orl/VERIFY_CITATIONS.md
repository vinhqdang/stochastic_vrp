# Citations to verify before submission (ORL note)

## Cited in `regret_stopping.tex`: checks still open

| Key | Field to check |
|---|---|
| `dang2027baton` | Co-author first names (given as initials H.-V. Vu, P.-S. Nguyen in the brief). |
| `bertazzi2020restocking` | Issue number. Omitted because I am not sure of it; volume 68, pages 671–675 and the DOI were taken as VERIFIED in `NOVELTY_ORL.md`. |
| `poursoltani2022regret` | First author's given name (kept as "M."). Volume, issue and pages: only the year and the DOI are given. |
| `chawla2019pandora` | Cited as the arXiv preprint 1911.01632, Lemma 3.1 (time-varying buy cost). The published venue (FOCS 2020?) was not confirmed, so check it and cite the published version if it exists. |
| `karlin1994nonuniform` | Issue (6) and pages (542–571) are from memory. The DOI is VERIFIED. |
| `koller1996sequence`, `baxter1977stopping` | Issue numbers are from memory. The DOIs are VERIFIED. |

## Not cited: verify or read first

- Kim & Fan, "Robust and consistent ski rental with distributional advice", arXiv:2603.29233.
  - It is the closest source for Corollary 1(a) (per-day robustness constraints, Lemma 5.1).
  - It is not cited because I do not know the authors' given names.
  - Add it if confirmed; it is the closest prior art for the box form.
- Shin, Lee, Lee & An (ICML 2023) and Shin, Lee & An (arXiv:2312.02547), multi-option ski
  rental. Not read in full; they use the vocabulary the note avoids. Consider citing in
  the introduction after reading.
- Bienkowski, WAOA 2009 (fluctuating rental price). Full text not obtained.
- Philpott & Guan (2008) and Pereira & Pinto (1991). Only relevant if the cutting-plane DP
  for the frontier is mentioned. It is not, in the current text.
- Kuhn (1953) on behavioural versus mixed strategies. Replaced by Koller et al. (1996).
- A forward-citation search on Lotker et al. (2012) and Kim & Fan for additive-regret
  versions with stage-dependent prices (`NOVELTY_ORL.md`, risk 5).
