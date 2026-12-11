"""Exact piecewise-linear functions on [0, 1] (continuous, finitely many breakpoints)."""
from __future__ import annotations

import numpy as np

EPS = 1e-12


class PL:
    __slots__ = ("x", "y")

    def __init__(self, x, y):
        self.x = np.asarray(x, float)
        self.y = np.asarray(y, float)

    @staticmethod
    def line(a: float, b: float) -> "PL":
        """a + b c on [0, 1]."""
        return PL([0.0, 1.0], [a, a + b])

    def __call__(self, c):
        return np.interp(c, self.x, self.y)

    def add_line(self, a: float, b: float) -> "PL":
        return PL(self.x, self.y + a + b * self.x)

    def simplify(self) -> "PL":
        x, y = self.x, self.y
        ok = np.concatenate([[True], np.diff(x) > EPS])
        if not ok.all():
            x, y = x[ok], y[ok]
            x[-1] = 1.0
        keep = [0]
        for i in range(1, len(x) - 1):
            j = keep[-1]
            # drop i if collinear with neighbours
            s1 = (y[i] - y[j]) / (x[i] - x[j])
            s2 = (y[i + 1] - y[i]) / (x[i + 1] - x[i])
            if abs(s1 - s2) > 1e-9 * (1 + abs(s1)):
                keep.append(i)
        keep.append(len(x) - 1)
        return PL(x[keep], y[keep])

    @property
    def n(self) -> int:
        return len(self.x)


def _merge_x(*fs):
    xs = np.unique(np.concatenate([f.x for f in fs]))
    out = [xs[0]]
    for v in xs[1:]:
        if v - out[-1] > EPS:
            out.append(v)
    out[-1] = 1.0
    return np.array(out)


def pmax(fs) -> PL:
    """Upper envelope of a list of PL functions (exact, with crossing points)."""
    fs = list(fs)
    if len(fs) == 1:
        return fs[0]
    xs = _merge_x(*fs)
    Y = np.array([f(xs) for f in fs])                     # (n_f, n_x)
    pts_x, pts_y = [xs[0]], [Y[:, 0].max()]
    for i in range(len(xs) - 1):
        x0, x1 = xs[i], xs[i + 1]
        y0, y1 = Y[:, i], Y[:, i + 1]
        # every f is affine on [x0, x1]; envelope breakpoints at pairwise crossings
        cand = []
        sl = (y1 - y0) / (x1 - x0)
        for a in range(len(fs)):
            for b in range(a + 1, len(fs)):
                ds = sl[a] - sl[b]
                if abs(ds) > 1e-15:
                    t = x0 + (y0[b] - y0[a]) / ds
                    if x0 + EPS < t < x1 - EPS:
                        cand.append(t)
        for t in sorted(cand):
            v = (y0 + sl * (t - x0)).max()
            pts_x.append(t)
            pts_y.append(v)
        pts_x.append(x1)
        pts_y.append(y1.max())
    return PL(pts_x, pts_y).simplify()


def running_min(f: PL) -> PL:
    """g(c) = min_{0 <= c' <= c} f(c')."""
    xs, ys = f.x, f.y
    px, py = [xs[0]], [ys[0]]
    cur = ys[0]
    for i in range(len(xs) - 1):
        x0, x1, y0, y1 = xs[i], xs[i + 1], ys[i], ys[i + 1]
        if y1 >= cur - EPS and y0 >= cur - EPS:
            px.append(x1); py.append(cur)
            continue
        if y0 > cur + EPS:                   # enters below cur inside the segment
            t = x0 + (cur - y0) * (x1 - x0) / (y1 - y0)
            px.append(t); py.append(cur)
        if y1 < cur:
            px.append(x1); py.append(y1)
            cur = y1
        else:
            px.append(x1); py.append(cur)
    # de-duplicate
    X, Y = [px[0]], [py[0]]
    for a, b in zip(px[1:], py[1:]):
        if a - X[-1] > EPS:
            X.append(a); Y.append(b)
        else:
            Y[-1] = min(Y[-1], b)
    X[-1] = 1.0
    return PL(X, Y).simplify()
