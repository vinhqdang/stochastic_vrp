"""PYXIS Revision 1, section D: synthetic missions for independent validation.

synth(seed) -> (Instance, K, T, meta) with rng = default_rng(77_000_000 + seed). The grid and the
energy model are those of engine.Params; the prior shape, the sweep hazard, the visibility prior,
the gauge error and the leg noise are drawn here, in the order of SPEC_R1.md section D:

  K, T, shape (ring | sector | clusters | corridor), shape parameters, total prior mass,
  seed of the smooth hazard field, hbar, a, r, visibility prior, sigB, cv_leg, true cell.

Hazard: h_v = min(0.5, hbar * exp(a Z_v) / mean(exp(a Z))), Z = r Z_q + sqrt(1-r^2) Z_f, where
Z_q are the normal scores of the ranks of q and Z_f is the standardised smooth field of
engine.make_hazard (same smoothing, its own seed).
"""

from __future__ import annotations

import math
from dataclasses import replace
from functools import lru_cache

import numpy as np
from scipy.stats import norm, rankdata

from engine import Grid, Instance, Params, _gauss_smooth, lognormal_prior, make_grid

SHAPES = ("ring", "sector", "clusters", "corridor")
KS = (1, 2, 3)
TS = (4, 8, 12, 18)
RS = (-0.6, 0.0, 0.6)
SEED_OFFSET = 77_000_000


@lru_cache(maxsize=None)
def grid() -> Grid:
    return make_grid(Params())


def _ring(g: Grid, rng, cell: float) -> np.ndarray:
    """lognormal distance (median U(0.8,3) km, sd of log U(0.4,1)), uniform bearing"""
    median = rng.uniform(0.8, 3.0)
    sdlog = rng.uniform(0.4, 1.0)
    return lognormal_prior(g, median=median, sdlog=sdlog, cell=cell)


def _sector(g: Grid, rng, cell: float) -> np.ndarray:
    """ring times exp(4 cos(bearing - b0)), b0 uniform"""
    q = _ring(g, rng, cell)
    b0 = rng.uniform(0.0, 2.0 * math.pi)
    theta = np.arctan2(g.y, g.x)
    return q * np.exp(4.0 * np.cos(theta - b0))


def _clusters(g: Grid, rng) -> np.ndarray:
    """2 to 4 isotropic Gaussian clusters, centres uniform in area within 4 km, sd U(0.3,0.8) km,
    Dirichlet(1) weights; each cluster draws its own sd"""
    n = int(rng.integers(2, 5))
    centres, sds = [], []
    for _ in range(n):
        r = 4.0 * math.sqrt(rng.uniform())
        th = 2.0 * math.pi * rng.uniform()
        centres.append((r * math.cos(th), r * math.sin(th)))
        sds.append(rng.uniform(0.3, 0.8))
    w = rng.dirichlet(np.ones(n))
    q = np.zeros(g.C)
    for (cx, cy), s, wk in zip(centres, sds, w):
        q += wk * np.exp(-((g.x - cx) ** 2 + (g.y - cy) ** 2) / (2.0 * s * s)) / (2.0 * math.pi * s * s)
    return q


def _polyline_dist(x: np.ndarray, y: np.ndarray, pts) -> np.ndarray:
    best = np.full(x.shape, np.inf)
    for a, b in zip(pts[:-1], pts[1:]):
        ab = b - a
        t = np.clip(((x - a[0]) * ab[0] + (y - a[1]) * ab[1]) / float(ab @ ab), 0.0, 1.0)
        best = np.minimum(best, np.hypot(x - (a[0] + t * ab[0]), y - (a[1] + t * ab[1])))
    return best


def _corridor(g: Grid, rng) -> np.ndarray:
    """polyline of 4 legs of 1.2 km from the launch point, first bearing uniform, 3 turns N(0,0.6) rad;
    density exp(-d^2 / (2 * 0.3^2)) in the distance d to the polyline"""
    heading = rng.uniform(0.0, 2.0 * math.pi)
    turns = rng.normal(0.0, 0.6, size=3)
    pts = [np.zeros(2)]
    for k in range(4):
        if k > 0:
            heading += turns[k - 1]
        pts.append(pts[-1] + 1.2 * np.array([math.cos(heading), math.sin(heading)]))
    d = _polyline_dist(g.x, g.y, pts)
    return np.exp(-d ** 2 / (2.0 * 0.3 ** 2))


def zfield(g: Grid, p: Params, field_seed: int) -> np.ndarray:
    """Standardised smooth field of engine.make_hazard (same code path, returns z instead of h)."""
    n = int(round(p.rmax / p.cell))
    size = 2 * n + 1
    white = np.random.default_rng(field_seed).standard_normal((size, size))
    sm = _gauss_smooth(white, p.field_sd)
    z = sm[g.i + n, g.j + n]
    return (z - z.mean()) / z.std()


def _build(seed: int) -> dict:
    """All quantities of synth(seed), including the intermediate Z scores (used by the tests)."""
    rng = np.random.default_rng(SEED_OFFSET + int(seed))
    g = grid()
    base = Params()
    cell = base.cell
    C = g.C

    K = int(rng.integers(1, 4))                       # uniform on {1,2,3}
    T = int(TS[int(rng.integers(0, len(TS)))])        # uniform on {4,8,12,18}
    shape = SHAPES[int(rng.integers(0, len(SHAPES)))]
    if shape == "ring":
        q = _ring(g, rng, cell)
    elif shape == "sector":
        q = _sector(g, rng, cell)
    elif shape == "clusters":
        q = _clusters(g, rng)
    else:
        q = _corridor(g, rng)
    q = np.asarray(q, dtype=np.float64).copy()
    q[g.d0 == 0.0] = 0.0                              # origin cell gets no prior mass
    mass = rng.uniform(0.7, 0.95)
    q *= mass / q.sum()

    field_seed = int(rng.integers(0, 2 ** 31 - 1))
    zf = zfield(g, base, field_seed)
    zq = norm.ppf((rankdata(q) - 0.5) / C)            # normal scores of the ranks of q
    hbar = math.exp(rng.uniform(math.log(0.002), math.log(0.03)))
    a = rng.uniform(0.3, 1.8)
    r = float(RS[int(rng.integers(0, len(RS)))])
    z = r * zq + math.sqrt(1.0 - r * r) * zf
    w = np.exp(a * z)
    h = np.minimum(0.5, hbar * w / w.mean())

    vis = rng.dirichlet([5.0, 3.0, 2.0])
    sigB = rng.uniform(2.0, 10.0)
    cv = rng.uniform(0.05, 0.2)
    params = replace(base, vis_P=tuple(float(x) for x in vis), sigB=float(sigB), cv_leg=float(cv))

    pr = np.append(q, 1.0 - mass)                     # true cell from q, or none (-1)
    idx = int(rng.choice(C + 1, p=pr))
    true_cell = idx if idx < C else -1

    inst = Instance(g, params, q, h, true_cell)
    meta = dict(shape=shape, hbar=float(hbar), a=float(a), r=r)
    return dict(inst=inst, K=K, T=T, meta=meta, zf=zf, zq=zq, z=z, field_seed=field_seed,
                mass=float(mass))


def synth(seed: int):
    """Returns (Instance, K, T, meta) for the synthetic mission with this seed."""
    d = _build(seed)
    return d["inst"], d["K"], d["T"], d["meta"]
