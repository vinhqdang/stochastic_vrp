# PYXIS (paper 13)
*The price of a drone: state-dependent resource pricing for stochastic search.* Self-contained: imports nothing from `svrpspd_wdro/` and shares no code, instances or results with the other papers.

| File | Content |
|---|---|
| `pyxis.tex`, `results.tex`, `discussion.tex`, `conclusion.tex`, `references.bib` | manuscript |
| `pyxis_supplement.tex` | supplement: parameters, synthetic missions, further tables, sensitivity details, history of the experiments |
| `build.sh` | compiles both documents, which refer to each other |
| `tables/`, `figures/` | written by the scripts below, never edited by hand (except `tables/numbers.tex`) |
| `cover_letter.tex` | letter to the editor |
| `submission_nrl/` | package submitted to Naval Research Logistics on 24 December 2026 |
| `PROJECT.md` | specification, go/no-go tests, protocol and its changes |
| `VERIFY_CITATIONS.md` | sources not read in full |
| `data/incidents.csv` | 213 incidents (year, displacement), CC BY-NC-SA 4.0 |
| `code/engine.py` | grid, battery and hazard model, turn-back recursion, route search, mission simulator |
| `code/policies.py` | fleet pricing and compared methods |
| `code/run.py`, `main.sh`, `extra.sh`, `extra2.sh`, `extra3.sh`, `extra4.sh`, `extra5.sh`, `sens.sh`, `sens2.sh`, `sens3.sh` | experiments; the extra scripts add methods and parameter values on the same missions |
| `code/analyse.py`, `sens_table.py`, `figures.py` | tables, numbers in the text, figures |
| `code/figures_algo.py` | the two figures of the worked example (Section 4.3) |
| `code/theory_check.py`, `theory_index_b.py`, `small_exact.py`, `exact_model.py` | numerical checks of the theorems, small exact models |
| `code/calibrate.py`, `flight_rule.py`, `prep_incidents.py`, `test_engine.py` | calibration, shape of the turn-back rule, data preparation, tests |

Reproduce (from `code/`, 4 cores, Python 3.11, numpy, scipy, numba, matplotlib):
```
python -m pytest -q
bash main.sh OUT/main; bash extra.sh OUT/extra; bash extra2.sh OUT/extra2; bash extra3.sh OUT/extra3; bash extra4.sh OUT/extra4; bash extra5.sh OUT/extra5 OUT/sens4   # about 10 h; finished parts are skipped, delete *.part after an interruption
bash sens.sh OUT/sens; bash sens2.sh OUT/sens2; bash sens3.sh OUT/sens3                                                          # about 3 h
python analyse.py OUT/main OUT/extra OUT/extra2 OUT/extra3 OUT/extra4 OUT/extra5 && python figures.py OUT/main OUT/extra OUT/extra2 OUT/extra3 OUT/extra4 OUT/extra5
python sens_table.py OUT/sens OUT/sens2 OUT/sens3 OUT/main OUT/extra OUT/extra2 OUT/extra3 OUT/extra4 OUT/extra5
python figures_algo.py; python small_exact.py; python flight_rule.py; python theory_check.py; python theory_index_b.py
cd .. && bash build.sh
```

## Revision 1 (code/SPEC_R1.md)

Run from `code/`; OUT is any directory; finished parts are skipped when a script is started again.

| Command | Result |
|---|---|
| `python3 small_general.py`, `python3 general_table.py` | exact optima on general sorties, `tables/small_general.tex`, `tables/general.tex`, `tables/general_cost.tex` |
| `python3 theory_r1.py` | numerical checks of the index and price theorems |
| `bash r1.sh OUT` | synthetic missions (tuning, test) and common pool on the Yosemite incidents |
| `bash r1b.sh OUT` | lower ends of the parameter grids for the synthetic missions |
| `bash r1c.sh OUT` | discretisation of the price table |
| `python3 analyse_r1.py synth OUT/tune OUT/test` | `tables/synth.tex` |
| `python3 analyse_r1.py yosemite OUT/pool` | `tables/pool_yosemite.tex` |
| `python3 -m pytest -q test_pool.py test_synth.py` | tests |
| `bash r1d.sh OUT` | wider grids of the whole methods, added after the first analysis |
| `python3 subgroup_table.py ANALYSIS.txt` | `tables/subgroups.tex` from the printed output of `analyse_r1.py synth` |
| `python3 abs_table.py DIR..` | `tables/absolute.tex`, same directories as `analyse.py` |
| `python3 rescue_game.py` | numerical check of the proposition on the rescue game |
| `python3 factor_check.py` | numerical check of the bound 1/e for the factor |
| `python3 strata_table.py OUT/tune OUT/test` | `tables/strata.tex`; needs the runs of `r1e.sh` as well |
| `bash sens4.sh OUT/sens4; python map_table.py OUT/main OUT/extra OUT/extra2 OUT/extra3 OUT/extra4 OUT/extra5 OUT/sens4` | wrong hazard map on the random numbers of the main experiment (`tables/map.tex`), random keys with ten times the budget (printed) |
| `python3 main_cost.py DIR..` | `tables/main_cost.tex`, same directories as `analyse.py` |
| `python3 const_check.py` | numerical check of the proposition on a constant price |
| `bash r1e.sh OUT; python3 scaled_table.py OUT` | constant prices scaled to each mission, `tables/scaled.tex`; OUT also holds the runs of `r1.sh` |
| `bash r2.sh OUT2` | unused slots in the main experiment, wide candidate pool on synthetic missions (SPEC_R1.md, section F), about 2.5 h |
| `python3 skip_check.py MAIN OUT2` | effect of comparing a sortie with an unused slot (printed) |
| `python3 wide_table.py OUT OUT2` | `tables/wide.tex`, usual and wide candidates on the same missions |
