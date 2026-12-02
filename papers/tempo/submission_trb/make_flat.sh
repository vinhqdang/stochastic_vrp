#!/bin/sh
# Builds the TR Part B package (double-anonymised review). Run from papers/tempo/.
set -e
T=$(mktemp -d)
python3 submission_trb/anon_source.py tempo.tex $T/tempo.tex
cp tempo.bib tables/*.tex figures/fig_rmse.pdf figures/fig_sz.pdf $T/
(cd $T && pdflatex -interaction=nonstopmode tempo >/dev/null && bibtex tempo >/dev/null \
  && pdflatex -interaction=nonstopmode tempo >/dev/null && pdflatex -interaction=nonstopmode tempo | grep "Output written")
cp $T/tempo.pdf submission_trb/TEMPO_TRB_manuscript_anonymised.pdf
(cd $T && rm -f tempo.aux tempo.log tempo.out tempo.blg tempo.spl tempo.pdf)
rm -f submission_trb/TEMPO_TRB_latex.zip submission_trb/TEMPO_TRB_manuscript.pdf
(cd $T && zip -q -r - .) > submission_trb/TEMPO_TRB_latex_anonymised.zip
cp figures/fig_rmse.pdf submission_trb/Figure_1.pdf
cp figures/fig_sz.pdf submission_trb/Figure_2.pdf
rm -rf $T
echo built
