#!/bin/sh
# Regenerate tables, numbers and figures from manuscript_results/seq, then compile the manuscript.
set -e
cd "$(dirname "$0")"
${PYTHON:-python} make_tables.py
pdflatex -interaction=nonstopmode ipr_access.tex >/dev/null
bibtex ipr_access >/dev/null
pdflatex -interaction=nonstopmode ipr_access.tex >/dev/null
pdflatex -interaction=nonstopmode ipr_access.tex
