#!/bin/bash
# bash build.sh : compiles the paper and the supplement, which refer to each other
for i in 1 2 3; do for f in pyxis pyxis_supplement; do pdflatex -interaction=nonstopmode $f >/dev/null; [ $i = 1 ] && bibtex $f >/dev/null; done; done
pdflatex -interaction=nonstopmode pyxis >/dev/null; grep -HE "Overfull|undefined|multiply|Output written" pyxis.log pyxis_supplement.log
