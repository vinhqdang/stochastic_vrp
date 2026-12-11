"""Figure for regret_stopping.tex: requirement functions of the three-sequence example.

Writes fig_requirement.tex (pgfplots, standalone) and compiles it to fig_requirement.pdf.
Run from this directory:  python make_figs.py
"""
from __future__ import annotations

import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent

# Example 1: H_1 = 4, H_2 = 2, E = 6, B = 1, G = ({0}, {0, 2}, {1, 2}).
#  rho_2(c) = max(4 - 2c, 2 + 4c)                       (stage 2, load 0)
#  child term at stage 1: runmin(rho_2)(c) - 2c = 4 - 4c on [0, 1/3], 10/3 - 2c after
#  breach line at stage 1: 2c ;  rho_1 = max of the two;  r* = min rho_1 = 5/3 at c = 5/6

TEX = r"""\documentclass[border=2pt]{standalone}
\usepackage{pgfplots}
\pgfplotsset{compat=1.16}
\begin{document}
\begin{tikzpicture}
\begin{axis}[width=7.6cm,height=5.2cm,xmin=0,xmax=1,ymin=0,ymax=6.2,
  xlabel={survival $c$},ylabel={required $\Phi+r$},
  legend style={font=\scriptsize,at={(0.02,0.98)},anchor=north west,draw=none,fill=none},
  tick label style={font=\scriptsize},label style={font=\small}]
\addplot[densely dashed,thick,gray] coordinates {(0,4) (1/3,10/3) (1,6)};
\addlegendentry{$\rho_{2,0}(c)$}
\addplot[dotted,very thick,black] coordinates {(0,4) (1/3,8/3) (1,4/3)};
\addlegendentry{$\check\rho_{2,0}(c)-(H_1-H_2)c$}
\addplot[thin,black] coordinates {(0,0) (1,2)};
\addlegendentry{breach line at stage 1: $2c$}
\addplot[very thick,blue] coordinates {(0,4) (1/3,8/3) (5/6,5/3) (1,2)};
\addlegendentry{$\rho_{1,0}(c)$}
\addplot[only marks,mark=*,mark size=1.6pt,blue] coordinates {(5/6,5/3)};
\node[font=\scriptsize,anchor=north] at (axis cs:5/6,1.55) {$r^*=5/3$};
\draw[gray,thin] (axis cs:0,4/3) -- (axis cs:1,4/3);
\node[font=\scriptsize,anchor=south east,gray] at (axis cs:1,4/3) {best two-sequence value $4/3$};
\end{axis}
\end{tikzpicture}
\end{document}
"""


def main():
    src = HERE / "fig_requirement.tex"
    src.write_text(TEX)
    subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", src.name],
                   cwd=HERE, check=True, stdout=subprocess.DEVNULL)
    for ext in (".aux", ".log"):
        (HERE / ("fig_requirement" + ext)).unlink(missing_ok=True)
    print("wrote", HERE / "fig_requirement.pdf")


if __name__ == "__main__":
    main()
