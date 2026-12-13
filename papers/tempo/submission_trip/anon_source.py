"""Write a single-file, anonymised copy of tempo_trip.tex for the Elsevier portal.

Usage: python3 anon_source.py tempo_trip.tex tempo_trip.bbl OUT.tex

- every \\ifanon A \\else B \\fi block is replaced by A (no author details
  in the source);
- every \\input{tables/x} is replaced by the contents of tables/x.tex;
- the bibliography commands are replaced by the BibTeX output (.bbl);
- figures are referenced as PNG files next to the .tex (fig_*.png).
"""
import re
import sys
from pathlib import Path

src, bbl, dst = map(Path, sys.argv[1:4])
s = src.read_text()
s = re.sub(r"\A(%%.*\n)+", "", s)  # drop the header comments
s = s.replace("\\newif\\ifanon\n\\ifdefined\\anonmode \\anontrue \\else \\anonfalse \\fi\n", "")
pat = re.compile(r"^\\ifanon\n(.*?)^\\else\n.*?^\\fi\n", re.S | re.M)
s, n = pat.subn(lambda m: m.group(1), s)
assert n >= 2, n
s = re.sub(r"\\input\{tables/([^}]+)\}",
           lambda m: (src.parent / "tables" / f"{m.group(1)}.tex").read_text().rstrip("\n"), s)
s = re.sub(r"\\includegraphics(\[[^]]*\])?\{submission_trip/figures/([^}]+)\}",
           lambda m: f"\\includegraphics{m.group(1) or ''}{{{m.group(2)}.png}}", s)
bib = "\\bibliographystyle{elsarticle-harv}\n\\bibliography{tempo_trip}\n"
assert bib in s
s = s.replace(bib, bbl.read_text())
# Author names may appear only in the third-person BATON reference (Dang, Vu and Nguyen 2027).
chk = re.sub(r"\\bibitem\[\{Dang et~al\.\(2027\).*?(?=\\bibitem|\\end\{thebibliography\})", "", s, flags=re.S)
assert "Optimal-stopping recourse" not in chk  # the BATON item was found and removed for the check
for bad in ("Quang", "Dang", "buv.edu", "BUV", "British University", "github.com/vinhqdang",
            "Dat Le", "Dinh", "datla", "uef.edu", "UEF", "UEH", "ueh.edu", "Economics and Finance",
            "University of Economics Ho Chi Minh City", "Millennia", "maeducation", "Nguyen",
            "Hoang-Viet", "Phuc-Son", "\\input{", "\\ifanon", "\\bibliography{"):
    assert bad not in chk, bad
assert not re.search(r"\bVu\b", chk), "Vu"
assert "did not receive any specific grant" not in s
dst.write_text(s)
print(f"resolved {n} anonymisation blocks -> {dst}")
