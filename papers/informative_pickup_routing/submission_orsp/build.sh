#!/bin/sh
# Build ipr_orsp.pdf and ESM_1.pdf (they reference each other through xr-hyper).

cd "$(dirname "$0")"
for i in 1 2; do
  pdflatex -interaction=nonstopmode -halt-on-error ipr_orsp.tex >/dev/null || true
  bibtex ipr_orsp >/dev/null || true
  pdflatex -interaction=nonstopmode -halt-on-error ESM_1.tex >/dev/null || true
  bibtex ESM_1 >/dev/null || true
done
pdflatex -interaction=nonstopmode -halt-on-error ipr_orsp.tex >/dev/null
pdflatex -interaction=nonstopmode -halt-on-error ESM_1.tex >/dev/null
pdflatex -interaction=nonstopmode -halt-on-error ipr_orsp.tex >/dev/null
pdflatex -interaction=nonstopmode -halt-on-error ESM_1.tex >/dev/null
pdflatex -interaction=nonstopmode title_page.tex >/dev/null
