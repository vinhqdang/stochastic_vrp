#!/bin/sh
# CAIE package (double-anonymised). Run from papers/transvrp/ after a full
# build of transvrp.tex (needs transvrp.bbl). The LaTeX ZIP holds exactly one
# .tex file and the PNG figures; the anonymised PDF is compiled from it.
set -e
O=submission_caie
T=$(mktemp -d)
python3 $O/anon_source.py transvrp.tex transvrp.bbl $T/transvrp.tex
rm -f $O/Figure_*.png
i=0
for f in $(grep -o 'includegraphics\[[^]]*\]{[a-z_]*\.png' $T/transvrp.tex | sed 's/.*{//; s/\.png$//'); do
  i=$((i+1))
  pdftoppm -png -r 300 -singlefile figures/$f.pdf $T/$f
  cp $T/$f.png $O/Figure_$i.png
done
rm -f $O/TRANSVRP_CAIE_latex_anonymised.zip
(cd $T && zip -q src.zip transvrp.tex *.png)
mv $T/src.zip $O/TRANSVRP_CAIE_latex_anonymised.zip
(cd $T && pdflatex -interaction=nonstopmode transvrp >/dev/null && pdflatex -interaction=nonstopmode transvrp >/dev/null \
  && pdflatex -interaction=nonstopmode transvrp > build.log; grep "Output written" build.log; \
  if grep -E "(Reference|Citation).*undefined|^!" build.log; then echo "BUILD PROBLEM"; exit 1; fi)
cp $T/transvrp.pdf $O/TRANSVRP_CAIE_manuscript_anonymised.pdf
rm -rf $T
echo "built ($i figures)"
