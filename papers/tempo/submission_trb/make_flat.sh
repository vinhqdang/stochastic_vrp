#!/bin/sh
# Builds the TR Part B package (double-anonymised review). Run from papers/tempo/
# after a full build of tempo.tex (needs tempo.bbl).
# The LaTeX ZIP holds exactly one .tex file and the PNG figures.
set -e
T=$(mktemp -d)
python3 submission_trb/anon_source.py tempo.tex tempo.bbl $T/tempo.tex
rm -f submission_trb/Figure_*.png submission_trb/Figure_*.pdf
i=0
for f in $(grep -o 'includegraphics\[[^]]*\]{fig_[a-z_]*' $T/tempo.tex | sed 's/.*{//'); do
  i=$((i+1))
  pdftoppm -png -r 300 -singlefile figures/$f.pdf $T/$f
  cp $T/$f.png submission_trb/Figure_$i.png
done
rm -f submission_trb/TEMPO_TRB_latex_anonymised.zip
(cd $T && zip -q tempo_src.zip tempo.tex fig_*.png)
mv $T/tempo_src.zip submission_trb/TEMPO_TRB_latex_anonymised.zip
(cd $T && pdflatex -interaction=nonstopmode tempo >/dev/null && pdflatex -interaction=nonstopmode tempo >/dev/null \
  && pdflatex -interaction=nonstopmode tempo > build.log; grep "Output written" build.log; \
  if grep -E "undefined|^!" build.log; then echo "BUILD PROBLEM"; exit 1; fi)
cp $T/tempo.pdf submission_trb/TEMPO_TRB_manuscript_anonymised.pdf
rm -rf $T
echo "built ($i figures)"
