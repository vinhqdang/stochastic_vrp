# PYXIS (paper 13)
*The price of a drone: searching for a missing person with a fleet that may not come back.* Self-contained: imports nothing from `svrpspd_wdro/` and shares no code, instances or results with the other papers.

| File | Content |
|---|---|
| `pyxis.tex`, `results.tex`, `discussion.tex`, `references.bib` | manuscript |
| `tables/`, `figures/` | written by the scripts below, never edited by hand |
| `cover_letter.tex` | letter to the editor |
| `PROJECT.md` | specification, go/no-go tests, protocol and its changes |
| `VERIFY_CITATIONS.md` | sources not read in full |
| `data/incidents.csv` | 213 incidents (year, displacement), CC BY-NC-SA 4.0 |
| `code/engine.py` | grid, battery and hazard model, turn-back recursion, route search, mission simulator |
| `code/policies.py` | fleet pricing and compared methods |
| `code/run.py`, `main.sh`, `sens.sh` | experiments |
| `code/analyse.py`, `sens_table.py`, `figures.py` | tables, numbers in the text, figures |
| `code/theory_check.py`, `theory_index_b.py`, `small_exact.py`, `exact_model.py` | numerical checks of the theorems, small exact models |
| `code/calibrate.py`, `flight_rule.py`, `prep_incidents.py`, `test_engine.py` | calibration, shape of the turn-back rule, data preparation, tests |

Reproduce (from `code/`, 4 cores, Python 3.11, numpy, scipy, numba, matplotlib):
```
python -m pytest -q
bash main.sh OUT/main        # about 5 h
bash sens.sh OUT/sens        # about 1 h
python analyse.py OUT/main && python sens_table.py OUT/sens && python figures.py OUT/main
python small_exact.py; python flight_rule.py; python theory_check.py; python theory_index_b.py
cd .. && pdflatex pyxis && bibtex pyxis && pdflatex pyxis && pdflatex pyxis
```
