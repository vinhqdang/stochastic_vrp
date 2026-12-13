#!/bin/sh
# Builds the TRIP package (double-anonymised review). Run from papers/tempo/.
# Produces the anonymised manuscript PDF and a LaTeX ZIP holding exactly one .tex
# file (tables and bibliography inlined, no author details) plus the PNG figures.
set -e
B=$(mktemp -d); T=$(mktemp -d)
cp tempo_trip.tex tempo_trip.bib $B/
cp -r tables $B/tables
mkdir -p $B/submission_trip && cp -r submission_trip/figures $B/submission_trip/figures
(cd $B && pdflatex -interaction=nonstopmode tempo_trip >/dev/null && bibtex tempo_trip >/dev/null \
  && pdflatex -interaction=nonstopmode tempo_trip >/dev/null && pdflatex -interaction=nonstopmode tempo_trip >/dev/null)
python3 submission_trip/anon_source.py $B/tempo_trip.tex $B/tempo_trip.bbl $T/tempo_trip.tex
rm -f submission_trip/Figure_*.png
i=0
for f in $(grep -o 'includegraphics\[[^]]*\]{fig_[a-z_]*' $T/tempo_trip.tex | sed 's/.*{//'); do
  i=$((i+1))
  pdftoppm -png -r 300 -singlefile submission_trip/figures/$f.pdf $T/$f
  cp $T/$f.png submission_trip/Figure_$i.png
done
rm -f submission_trip/TEMPO_TRIP_latex_anonymised.zip
(cd $T && zip -q tempo_src.zip tempo_trip.tex fig_*.png)
mv $T/tempo_src.zip submission_trip/TEMPO_TRIP_latex_anonymised.zip
(cd $T && pdflatex -interaction=nonstopmode tempo_trip >/dev/null && pdflatex -interaction=nonstopmode tempo_trip >/dev/null \
  && pdflatex -interaction=nonstopmode tempo_trip > build.log; grep "Output written" build.log; \
  if grep -E "undefined|^!" build.log; then echo "BUILD PROBLEM"; exit 1; fi)
cp $T/tempo_trip.pdf submission_trip/TEMPO_TRIP_manuscript_anonymised.pdf
rm -rf $B $T
echo "built ($i figures)"
