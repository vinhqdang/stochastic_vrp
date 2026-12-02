#!/bin/sh
# Builds the TR Part B package (double-anonymised review). Run from papers/tempo/
# after a full build of tempo.tex (needs tempo.bbl).
# The LaTeX ZIP holds exactly one .tex file and the PNG figures.
set -e
T=$(mktemp -d)
python3 submission_trb/anon_source.py tempo.tex tempo.bbl $T/tempo.tex
pdftoppm -png -r 300 -singlefile figures/fig_rmse.pdf $T/fig_rmse
pdftoppm -png -r 300 -singlefile figures/fig_sz.pdf $T/fig_sz
rm -f submission_trb/TEMPO_TRB_latex_anonymised.zip
(cd $T && zip -q tempo_src.zip tempo.tex fig_rmse.png fig_sz.png)
mv $T/tempo_src.zip submission_trb/TEMPO_TRB_latex_anonymised.zip
(cd $T && pdflatex -interaction=nonstopmode tempo >/dev/null && pdflatex -interaction=nonstopmode tempo >/dev/null \
  && pdflatex -interaction=nonstopmode tempo > build.log; grep "Output written" build.log; \
  if grep -E "undefined|^!" build.log; then echo "BUILD PROBLEM"; exit 1; fi)
cp $T/tempo.pdf submission_trb/TEMPO_TRB_manuscript_anonymised.pdf
cp $T/fig_rmse.png submission_trb/Figure_1.png
cp $T/fig_sz.png submission_trb/Figure_2.png
rm -f submission_trb/Figure_1.pdf submission_trb/Figure_2.pdf
rm -rf $T
echo built
