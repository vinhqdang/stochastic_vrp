#!/usr/bin/env bash
# Build the Operations Research Letters submission files from ../regret_stopping.tex.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=submission; TMP=$(mktemp -d)
pdflatex -interaction=nonstopmode regret_stopping.tex >/dev/null; bibtex regret_stopping >/dev/null
pdflatex -interaction=nonstopmode regret_stopping.tex >/dev/null; pdflatex -interaction=nonstopmode regret_stopping.tex >/dev/null
pdflatex -interaction=nonstopmode online_appendix.tex >/dev/null; pdflatex -interaction=nonstopmode online_appendix.tex >/dev/null
if grep -E "(Reference|Citation).*undefined|^!" regret_stopping.log online_appendix.log; then echo BUILD PROBLEM; exit 1; fi
cp regret_stopping.pdf "$OUT/Manuscript_regret_stopping.pdf"
cp online_appendix.pdf "$OUT/Online_Appendix.pdf"
# flat LaTeX: one .tex (bibliography inlined) + PNG figure
pdftoppm -r 300 -png -singlefile fig_requirement.pdf "$TMP/Figure_1"
python3 - "$TMP" <<'PY'
import sys,re
tmp=sys.argv[1]; s=open("regret_stopping.tex").read(); bbl=open("regret_stopping.bbl").read()
s=re.sub(r"\\bibliographystyle\{[^}]*\}\s*\n?","",s)
s=s.replace("\\bibliography{references}",bbl)
s=s.replace("fig_requirement.pdf","Figure_1.png")
open(f"{tmp}/regret_stopping.tex","w").write(s)
PY
(cd "$TMP" && pdflatex -interaction=nonstopmode regret_stopping.tex >/dev/null && pdflatex -interaction=nonstopmode regret_stopping.tex >/dev/null && grep -E "(Reference|Citation).*undefined|^!" regret_stopping.log && exit 1 || true)
rm -f "$OUT/regret_stopping_latex.zip"; (cd "$TMP" && zip -q "$OLDPWD/$OUT/regret_stopping_latex.zip" regret_stopping.tex Figure_1.png)
unzip -l "$OUT/regret_stopping_latex.zip"
rm -rf "$TMP"
