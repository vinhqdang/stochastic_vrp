"""Single-file, anonymised copy of transvrp.tex for the Elsevier portal.

Usage: python3 anon_source.py transvrp.tex transvrp.bbl OUT.tex

Header comments are dropped; every line-level \\ifanon A \\else B \\fi block
becomes A; numbers.tex and tables/*.tex are inlined; the bibliography
commands are replaced by the BibTeX output; figures are referenced as PNG
files next to the .tex.
"""
import re
import sys
from pathlib import Path

src, bbl, dst = map(Path, sys.argv[1:4])
root = src.parent
s = src.read_text()
s = re.sub(r"\A(%%.*\n)+\n*", "", s)
s = s.replace("\\newif\\ifanon\n\\ifdefined\\anonmode \\anontrue \\else \\anonfalse \\fi\n", "")
pat = re.compile(r"^\\ifanon\n(.*?)^\\else\n.*?^\\fi\n", re.S | re.M)
s, n = pat.subn(lambda m: m.group(1), s)
assert n == 1, n
s = re.sub(r"\\input\{(numbers|tables/[^}]+)\}",
           lambda m: (root / f"{m.group(1)}.tex").read_text().rstrip("\n"), s)
s = re.sub(r"\\includegraphics(\[[^]]*\])?\{figures/([^}.]+)(\.pdf)?\}",
           lambda m: f"\\includegraphics{m.group(1) or ''}{{{m.group(2)}.png}}", s)
bib = "\\bibliographystyle{elsarticle-harv}\n\\bibliography{references}\n"
assert bib in s
s = s.replace(bib, bbl.read_text())
for bad in ("Quang", "buv.edu", "British University", "github.com/vinhqdang",
            "\\input{", "\\ifanon", "\\bibliography{"):
    assert bad not in s, bad
dst.write_text(s)
print(f"resolved {n} anonymisation block(s) -> {dst}")
