#!/bin/sh
# Builds the flat LaTeX source ZIP for the C&OR portal (run from papers/tempo/).
set -e
T=$(mktemp -d)
sed -e 's#\\input{tables/#\\input{#g' -e 's#{figures/#{#g' tempo.tex > $T/tempo.tex
cp tempo.bib tables/*.tex figures/fig_rmse.pdf figures/fig_sz.pdf $T/
(cd $T && pdflatex -interaction=nonstopmode tempo >/dev/null && bibtex tempo >/dev/null \
  && pdflatex -interaction=nonstopmode tempo >/dev/null && pdflatex -interaction=nonstopmode tempo | grep "Output written" \
  && rm -f tempo.aux tempo.log tempo.out tempo.blg tempo.spl tempo.pdf)
rm -f submission_cor/TEMPO_COR_latex.zip
(cd $T && zip -q -r - .) > submission_cor/TEMPO_COR_latex.zip
cp tempo.pdf submission_cor/TEMPO_COR_manuscript.pdf
cp figures/fig_rmse.pdf submission_cor/Figure_1.pdf
cp figures/fig_sz.pdf submission_cor/Figure_2.pdf
rm -rf $T
echo built
