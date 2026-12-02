"""Write an anonymised copy of tempo.tex: every \\ifanon A \\else B \\fi
block is replaced by A, so the author's details are not in the source."""
import re, sys
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
s = s.replace("\\ifdefined\\anonmode \\anontrue \\else \\anonfalse \\fi", "\\anontrue")
pat = re.compile(r"^\\ifanon\n(.*?)^\\else\n.*?^\\fi\n", re.S | re.M)
s, n = pat.subn(lambda m: m.group(1), s)
assert n >= 2, n
for bad in ("Quang", "buv.edu", "British University", "github.com/vinhqdang"):
    assert bad not in s, bad
s = s.replace("\\input{tables/", "\\input{").replace("{figures/", "{")
open(dst, "w").write(s)
print(f"resolved {n} anonymisation blocks")
