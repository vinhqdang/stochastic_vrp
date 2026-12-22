"""PYXIS engine: grid, flight dynamics, stopping DP, route search, mission simulator.

Implements papers/pyxis/code/SPEC.md. Single thread per process (numba, no parallel).

Index conventions
-----------------
* Cells are indexed 0..C-1 (grid order: i outer, j inner, kept if in the 5 km disc).
* A route is an int64 array of cell indices in visiting order (length L).
* DP state s (0..L): s cells completed. State 0 is the base before launch; the
  next cell from state s is route[s] (0-based), whose marginal gain is gains[s].
* The gauge reads 100 (full) at every launch; the true charge is 100 - B with B fixed in a sortie, so readings alone
  carry no news about B except that the drone still flies. Reading grid -15..115 step 0.5 (index ir = 2*(reading + 15)).
* A sortie policy table cont[s, ir] (shape (L+1, NR), bool) says whether to fly on
  to route[s] (True) or turn home (False) at state s with reading READINGS[ir].
  cont[0, :] is always True (launch), cont[L, :] is always False.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numba import njit

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
NR_LO = -15
NR_HI = 115
STEP = 0.5
NR = int((NR_HI - NR_LO) / STEP) + 1  # reading nodes
READINGS = NR_LO + STEP * np.arange(NR)
NB = 21  # bias nodes: equal bins of [-2.5, 2.5], each node at the conditional mean of its bin
_edge = np.linspace(-2.5, 2.5, NB + 1)
_cdf = np.array([0.5 * math.erfc(-x / math.sqrt(2.0)) for x in _edge])
_pdf = np.exp(-0.5 * _edge ** 2) / math.sqrt(2.0 * math.pi)
BIAS_Z = (_pdf[:-1] - _pdf[1:]) / np.diff(_cdf)
BIAS_W = np.diff(_cdf) / (_cdf[-1] - _cdf[0])
# 5-point Gauss-Hermite rule for N(0,1) (probabilists'), nodes clipped to +-2.5
XI_N = np.clip(np.array([-2.8569700138, -1.3556261800, 0.0,
                         1.3556261800, 2.8569700138]), -2.5, 2.5)
XI_W = np.array([0.0112574113, 0.2220759220, 0.5333333333,
                 0.2220759220, 0.0112574113])
XI_W = XI_W / XI_W.sum()
CAP = 32  # route capacity used in route search (energy 100 allows at most ~12 cells)
BETAS = ((60.0, 1.0), (75.0, 1.0), (90.0, 1.0), (100.0, 1.0),     # (energy budget, weight of the return leg)
         (75.0, 0.0), (90.0, 0.0), (100.0, 0.0), (110.0, 0.0))    # weight 0: routes that need not come back
CAND_TOP = 300


# --------------------------------------------------------------------------- #
# Parameters, grid, hazard, instance
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Params:
    e_km: float = 100.0 / 15.0      # energy per km of cruise (battery 100 = 15 km)
    e_sweep: float = 8.3            # energy per swept cell
    cv_leg: float = 0.10            # leg energy noise (coefficient of variation)
    sigB: float = 5.0               # gauge bias sd (truncated at +-2.5 sd)
    h_km: float = 0.001             # transit hazard per km
    hz: float = 0.004               # sweep hazard scale
    hz_a: float = 0.8               # h_v = hz * exp(hz_a * Z - 0.32)
    hz_b: float = -0.32
    field_sd: float = 3.0           # Gaussian smoothing sd of hazard field (cells)
    vis_p: tuple = (0.80, 0.59, 0.33)
    vis_P: tuple = (0.5, 0.3, 0.2)
    cell: float = 0.25              # km
    rmax: float = 5.0               # km, grid disc radius
    battery: float = 100.0


@dataclass
class Grid:
    i: np.ndarray
    j: np.ndarray
    x: np.ndarray
    y: np.ndarray
    d0: np.ndarray   # distance of each cell centre from the origin (launch point)
    D: np.ndarray    # pairwise distances between cell centres

    @property
    def C(self) -> int:
        return int(self.d0.shape[0])


def make_grid(p: Params = Params()) -> Grid:
    n = int(round(p.rmax / p.cell))
    ii, jj = [], []
    for i in range(-n, n + 1):
        for j in range(-n, n + 1):
            if (i * p.cell) ** 2 + (j * p.cell) ** 2 <= p.rmax ** 2 + 1e-12:
                ii.append(i)
                jj.append(j)
    i = np.array(ii, dtype=np.int64)
    j = np.array(jj, dtype=np.int64)
    x = i * p.cell
    y = j * p.cell
    d0 = np.hypot(x, y)
    D = np.hypot(x[:, None] - x[None, :], y[:, None] - y[None, :])
    return Grid(i, j, x, y, d0, D)


def _gauss_smooth(a: np.ndarray, sd: float) -> np.ndarray:
    r = int(math.ceil(3 * sd))
    t = np.arange(-r, r + 1)
    k = np.exp(-0.5 * (t / sd) ** 2)
    k /= k.sum()
    out = np.apply_along_axis(lambda v: np.convolve(v, k, mode="same"), 0, a)
    out = np.apply_along_axis(lambda v: np.convolve(v, k, mode="same"), 1, out)
    return out


def make_hazard(grid: Grid, p: Params, field_seed: int) -> np.ndarray:
    """Sweep hazard h_v = hz * exp(hz_a * Z_v + hz_b), Z smooth and standardised over the grid."""
    n = int(round(p.rmax / p.cell))
    size = 2 * n + 1
    white = np.random.default_rng(field_seed).standard_normal((size, size))
    sm = _gauss_smooth(white, p.field_sd)
    z = sm[grid.i + n, grid.j + n]
    z = (z - z.mean()) / z.std()
    return np.minimum(0.5, p.hz * np.exp(p.hz_a * z + p.hz_b))


class Instance:
    """Prior q on the grid, sweep hazards, and the (optional) true cell."""

    def __init__(self, grid: Grid, params: Params, q: np.ndarray, h: np.ndarray,
                 true_cell: int = -1):
        self.grid = grid
        self.params = params
        self.q = np.asarray(q, dtype=np.float64)
        self.h = np.asarray(h, dtype=np.float64)
        self.true_cell = int(true_cell)
        self.hcost = -np.log1p(-self.h)           # -log(1 - h_v)
        self.bn = params.sigB * BIAS_Z            # bias nodes
        self.bw = BIAS_W.copy()
        self.pv = np.asarray(params.vis_p, dtype=np.float64)
        self.ps = np.asarray(params.vis_P, dtype=np.float64)

    @property
    def C(self) -> int:
        return self.grid.C

    @property
    def mass(self) -> float:
        return float(self.q.sum())

    def best_sortie(self, nlooks, w, seed):
        return best_sortie(self, nlooks, w, seed)


def make_instance(q, params: Params = Params(), field_seed: int = 0,
                  true_cell: int = -1, grid: Grid | None = None) -> Instance:
    if grid is None:
        grid = make_grid(params)
    h = make_hazard(grid, params, field_seed)
    return Instance(grid, params, np.asarray(q, dtype=np.float64), h, true_cell)


def lognormal_prior(grid: Grid, median: float = 1.6, sdlog: float = 1.1,
                    cell: float = 0.25) -> np.ndarray:
    """Cell masses of a lognormal distance (median, sd of log) with uniform bearing.

    q_v = (2-D density at the cell centre) * cell area; the origin cell gets 0.
    """
    r = grid.d0
    q = np.zeros(grid.C)
    ok = r > 0
    rr = r[ok]
    fr = np.exp(-(np.log(rr) - math.log(median)) ** 2 / (2 * sdlog ** 2)) / (
        rr * sdlog * math.sqrt(2 * math.pi))
    q[ok] = fr / (2 * math.pi * rr) * cell ** 2
    return q


# --------------------------------------------------------------------------- #
# Found mass and marginal gains
# --------------------------------------------------------------------------- #
def found_mass(inst: Instance, n) -> float:
    """F(S) = sum_v q_v sum_s P_s (1 - (1-p_s)^{n_v})."""
    n = np.asarray(n, dtype=np.float64)
    a = (1.0 - inst.pv)[None, :] ** n[:, None]
    return float(inst.q @ ((1.0 - a) @ inst.ps))


def marginal_gain(inst: Instance, n) -> np.ndarray:
    """Gain of one more look at each cell: q_v sum_s P_s p_s (1-p_s)^{n_v}."""
    n = np.asarray(n, dtype=np.float64)
    a = (1.0 - inst.pv)[None, :] ** n[:, None]
    return inst.q * ((inst.pv * inst.ps)[None, :] * a).sum(axis=1)


# --------------------------------------------------------------------------- #
# Stopping DP
# --------------------------------------------------------------------------- #
@njit(cache=True)
def _pret(x, a, cv):
    """P(return-leg use <= x), use = a*(1+cv*xi), xi clipped to +-2.5."""
    if a <= 0.0:
        return 1.0 if x >= 0.0 else 0.0
    t = (x / a - 1.0) / cv
    if t >= 2.5:
        return 1.0
    if t < -2.5:
        return 0.0
    return 0.5 * math.erfc(-t / math.sqrt(2.0))


@njit(cache=True)
def _dp_nb(route, gains, w, d0, D, hcell, e_km, e_sweep, cv, h_km, bn, bw,
           xn, xw, fixed, use_fixed):
    """Backward induction over (state, reading, bias node).

    Returns (G0, L0, cont): expected gain and loss probability of the sortie
    (launch at state 0 always), and the policy table (L+1, NR).
    If use_fixed, the decisions are taken from `fixed` instead of optimised.
    """
    L = route.shape[0]
    nb = bn.shape[0]
    nq = xn.shape[0]
    G = np.zeros((L + 1, NR, nb))
    Lm = np.zeros((L + 1, NR, nb))
    cont = np.zeros((L + 1, NR), dtype=np.bool_)
    alive = np.zeros(nb, dtype=np.bool_)
    Qc = np.zeros(nb)
    Qh = np.zeros(nb)
    Gc = np.zeros(nb)
    Lc = np.zeros(nb)
    Lh = np.zeros(nb)

    # readings that can occur at state s: the energy used so far, times 1 -+ 2.5 cv
    use = np.zeros(L + 1)
    for s in range(1, L + 1):
        use[s] = use[s - 1] + e_km * (d0[route[0]] if s == 1 else D[route[s - 2], route[s - 1]]) + e_sweep

    for s in range(L, 0, -1):
        ilo = max(0, int(math.floor((100.0 - use[s] * (1.0 + 2.5 * cv) - NR_LO) / STEP)) - 2)
        ihi = max(0, min(NR - 1, int(math.ceil((100.0 - use[s] * (1.0 - 2.5 * cv) - NR_LO) / STEP)) + 2))
        for ir in range(ilo):
            for ib in range(nb):
                Lm[s, ir, ib] = 1.0
        pos = route[s - 1]
        dback = d0[pos]
        ph_home = math.exp(-h_km * dback)
        d = 0.0
        surv = 0.0
        gn = 0.0
        if s < L:
            v = route[s]
            d = D[pos, v]
            surv = math.exp(-h_km * d) * (1.0 - hcell[v])
            gn = gains[s]
        for ir in range(ilo, ihi + 1):
            r = NR_LO + STEP * ir
            for ib in range(nb):
                x = r - bn[ib]
                if x < 0.0:
                    alive[ib] = False
                    Lm[s, ir, ib] = 1.0
                    continue
                alive[ib] = True
                Lh[ib] = 1.0 - _pret(x, e_km * dback, cv) * ph_home
                Qh[ib] = -w * Lh[ib]
                if s < L:
                    gc = 0.0
                    lc = 0.0
                    for k in range(nq):
                        e = (e_km * d + e_sweep) * (1.0 + cv * xn[k])
                        if x - e < 0.0:
                            lc += xw[k]
                        else:
                            f = ((r - e) - NR_LO) / STEP
                            i0 = int(math.floor(f))
                            if i0 < 0:
                                i0 = 0
                            if i0 > NR - 2:
                                i0 = NR - 2
                            fr = f - i0
                            Gn = (1.0 - fr) * G[s + 1, i0, ib] + fr * G[s + 1, i0 + 1, ib]
                            Ln = (1.0 - fr) * Lm[s + 1, i0, ib] + fr * Lm[s + 1, i0 + 1, ib]
                            gc += xw[k] * surv * (gn + Gn)
                            lc += xw[k] * ((1.0 - surv) + surv * Ln)
                    Gc[ib] = gc
                    Lc[ib] = lc
                    Qc[ib] = gc - w * lc
            choose = False
            if s < L:
                nc = 0.0
                nh = 0.0
                for ib in range(nb):
                    if alive[ib]:
                        nc += bw[ib] * Qc[ib]
                        nh += bw[ib] * Qh[ib]
                choose = nc > nh
                if use_fixed:
                    choose = fixed[s, ir]
            cont[s, ir] = choose
            for ib in range(nb):
                if alive[ib]:
                    if choose:
                        G[s, ir, ib] = Gc[ib]
                        Lm[s, ir, ib] = Lc[ib]
                    else:
                        G[s, ir, ib] = 0.0
                        Lm[s, ir, ib] = Lh[ib]
        for ir in range(ihi + 1, NR):               # not reachable: copy the decision of the last reachable reading
            cont[s, ir] = cont[s, ihi]

    # launch: state 0, reading 100, true charge 100 - b
    G0 = 0.0
    L0 = 0.0
    if L > 0:
        v = route[0]
        d = d0[v]
        surv = math.exp(-h_km * d) * (1.0 - hcell[v])
        gn = gains[0]
        for ib in range(nb):
            b = bn[ib]
            gc = 0.0
            lc = 0.0
            for k in range(nq):
                e = (e_km * d + e_sweep) * (1.0 + cv * xn[k])
                if 100.0 - b - e < 0.0:
                    lc += xw[k]
                else:
                    f = (100.0 - e - NR_LO) / STEP
                    i0 = int(math.floor(f))
                    if i0 < 0:
                        i0 = 0
                    if i0 > NR - 2:
                        i0 = NR - 2
                    fr = f - i0
                    Gn = (1.0 - fr) * G[1, i0, ib] + fr * G[1, i0 + 1, ib]
                    Ln = (1.0 - fr) * Lm[1, i0, ib] + fr * Lm[1, i0 + 1, ib]
                    gc += xw[k] * surv * (gn + Gn)
                    lc += xw[k] * ((1.0 - surv) + surv * Ln)
            G0 += bw[ib] * gc
            L0 += bw[ib] * lc
        for ir in range(NR):
            cont[0, ir] = True
    return G0, L0, cont


def stop_dp(inst: Instance, route, gain, w: float):
    """Optimal turn-back rule for a fixed route. Returns (value, gain, loss, cont)."""
    route = np.ascontiguousarray(route, dtype=np.int64)
    gain = np.ascontiguousarray(gain, dtype=np.float64)
    L = route.size
    if L == 0:
        return 0.0, 0.0, 0.0, np.zeros((1, NR), dtype=bool)
    p = inst.params
    G0, L0, cont = _dp_nb(route, gain, float(w), inst.grid.d0, inst.grid.D, inst.h,
                          p.e_km, p.e_sweep, p.cv_leg, p.h_km, inst.bn, inst.bw,
                          XI_N, XI_W, np.zeros((L + 1, NR), dtype=np.bool_), False)
    return float(G0 - w * L0), float(G0), float(L0), cont


def eval_policy(inst: Instance, route, gain, w: float, table: np.ndarray):
    """Value (gain - w*loss), gain and loss of a fixed policy table on the same DP model."""
    route = np.ascontiguousarray(route, dtype=np.int64)
    gain = np.ascontiguousarray(gain, dtype=np.float64)
    L = route.size
    p = inst.params
    G0, L0, _ = _dp_nb(route, gain, float(w), inst.grid.d0, inst.grid.D, inst.h,
                       p.e_km, p.e_sweep, p.cv_leg, p.h_km, inst.bn, inst.bw,
                       XI_N, XI_W, np.ascontiguousarray(table, dtype=np.bool_), True)
    return float(G0 - w * L0), float(G0), float(L0)


def rule_table(inst: Instance, route, reserve: float, back: float = 1.0) -> np.ndarray:
    """In-flight rule: at state s>=1 fly on to route[s] only if reading - E_next >= reserve,
    where E_next = energy to fly to route[s], sweep it and return home. Launch always."""
    route = np.asarray(route, dtype=np.int64)
    L = route.size
    cont = np.zeros((L + 1, NR), dtype=bool)
    if L == 0:
        cont[0, :] = True
        return cont
    cont[0, :] = True
    g = inst.grid
    p = inst.params
    for s in range(1, L):
        v = route[s]
        pos = route[s - 1]
        e_next = p.e_km * g.D[pos, v] + p.e_sweep + back * p.e_km * g.d0[v]
        cont[s, :] = (READINGS - e_next) >= reserve
    return cont


# --------------------------------------------------------------------------- #
# Flight dynamics
# --------------------------------------------------------------------------- #
@njit(cache=True)
def _fly_nb(route, cont, d0, D, hcell, e_km, e_sweep, cv, h_km, sigB, seed, out):
    """One sortie. Writes completed-look positions (indices into route) to out.
    Returns (number of completed looks, lost flag)."""
    np.random.seed(seed)
    z = np.random.standard_normal()
    while abs(z) > 2.5:
        z = np.random.standard_normal()
    bias = sigB * z
    true_c = 100.0 - bias
    L = route.shape[0]
    s = 0
    pos = -1
    nc = 0
    lost = False
    while True:
        rd = true_c + bias
        ir = int(math.floor((rd - NR_LO) / STEP + 0.5))
        if ir < 0:
            ir = 0
        if ir > NR - 1:
            ir = NR - 1
        if s < L and cont[s, ir]:
            v = route[s]
            if pos < 0:
                d = d0[v]
            else:
                d = D[pos, v]
            xi = np.random.standard_normal()
            if xi > 2.5:
                xi = 2.5
            elif xi < -2.5:
                xi = -2.5
            e = (e_km * d + e_sweep) * (1.0 + cv * xi)
            true_c -= e
            if true_c < 0.0:
                lost = True
                break
            ts = math.exp(-h_km * d)
            if np.random.random() < 1.0 - ts * (1.0 - hcell[v]):
                lost = True
                break
            out[nc] = s
            nc += 1
            pos = v
            s += 1
        else:
            if pos < 0:
                dback = 0.0
            else:
                dback = d0[pos]
            xi = np.random.standard_normal()
            if xi > 2.5:
                xi = 2.5
            elif xi < -2.5:
                xi = -2.5
            use = e_km * dback * (1.0 + cv * xi)
            true_c -= use
            if true_c < 0.0:
                lost = True
            elif np.random.random() < 1.0 - math.exp(-h_km * dback):
                lost = True
            break
    return nc, lost


@njit(cache=True)
def _mc_nb(route, gains, cont, d0, D, hcell, e_km, e_sweep, cv, h_km, sigB, N, seed):
    out = np.empty(route.shape[0], dtype=np.int64)
    gs = np.zeros(N)
    ls = np.zeros(N)
    for i in range(N):
        nc, lost = _fly_nb(route, cont, d0, D, hcell, e_km, e_sweep, cv, h_km, sigB,
                           seed + i, out)
        g = 0.0
        for k in range(nc):
            g += gains[out[k]]
        gs[i] = g
        ls[i] = 1.0 if lost else 0.0
    return gs, ls


def fly(inst: Instance, route, cont, rng: np.random.Generator):
    """Simulate one sortie. Returns (completed cells in order, lost flag)."""
    route = np.ascontiguousarray(route, dtype=np.int64)
    out = np.empty(route.size, dtype=np.int64)
    seed = int(rng.integers(0, 2 ** 31 - 1))
    p = inst.params
    nc, lost = _fly_nb(route, np.ascontiguousarray(cont, dtype=np.bool_), inst.grid.d0,
                       inst.grid.D, inst.h, p.e_km, p.e_sweep, p.cv_leg, p.h_km,
                       p.sigB, seed, out)
    return route[out[:nc]], bool(lost)


def mc_route(inst: Instance, route, gain, cont, N: int, seed: int):
    """Monte Carlo of N flights of the fly kernel; returns per-flight gain and loss arrays."""
    route = np.ascontiguousarray(route, dtype=np.int64)
    gain = np.ascontiguousarray(gain, dtype=np.float64)
    p = inst.params
    return _mc_nb(route, gain, np.ascontiguousarray(cont, dtype=np.bool_), inst.grid.d0,
                  inst.grid.D, inst.h, p.e_km, p.e_sweep, p.cv_leg, p.h_km, p.sigB,
                  int(N), int(seed))


# --------------------------------------------------------------------------- #
# Route construction helpers (numba)
# --------------------------------------------------------------------------- #
@njit(cache=True)
def _dd(a, b, d0, D, rw):
    if a < 0:
        if b < 0:
            return 0.0
        return d0[b]
    if b < 0:
        return rw * d0[a]
    return D[a, b]


@njit(cache=True)
def _plen(route, L, d0, D, rw=1.0):
    """Distance origin -> route[0..L-1] -> origin, return leg weighted by rw."""
    if L == 0:
        return 0.0
    t = d0[route[0]]
    for i in range(L - 1):
        t += D[route[i], route[i + 1]]
    return t + rw * d0[route[L - 1]]


@njit(cache=True)
def _contains(route, L, v):
    for i in range(L):
        if route[i] == v:
            return True
    return False


@njit(cache=True)
def _insert_once(route, L, cand, ncand, num, hk, beta, mu, hcost, d0, D,
                 e_km, e_sweep, h_km, rw=1.0, Hmax=np.inf):
    """Cheapest insertion: maximise (num_v - hk*dkm) / (dE + mu*(hcost_v + h_km*dkm))
    over cells and positions that keep nominal energy <= beta, accumulated hazard <= Hmax and numerator > 0."""
    cur_km = _plen(route, L, d0, D, rw)
    cur_E = e_km * cur_km + e_sweep * L
    cur_H = h_km * cur_km
    for i in range(L):
        cur_H += hcost[route[i]]
    best = -1.0
    bv = -1
    bp = -1
    for c in range(ncand):
        v = cand[c]
        if _contains(route, L, v):
            continue
        for p in range(L + 1):
            a = route[p - 1] if p > 0 else -1
            b = route[p] if p < L else -1
            dkm = _dd(a, v, d0, D, rw) + _dd(v, b, d0, D, rw) - _dd(a, b, d0, D, rw)
            dE = e_km * dkm + e_sweep
            if cur_E + dE > beta or cur_H + hcost[v] + h_km * dkm > Hmax:
                continue
            numer = num[v] - hk * dkm
            if numer <= 0.0:
                continue
            den = dE + mu * (hcost[v] + h_km * dkm)
            sc = numer / den
            if sc > best:
                best = sc
                bv = v
                bp = p
    if bv < 0:
        return L
    for i in range(L, bp, -1):
        route[i] = route[i - 1]
    route[bp] = bv
    return L + 1


@njit(cache=True)
def _local(route, L, d0, D, rw=1.0):
    """2-opt and or-opt (segments 1..3, both orientations) on route length. Same cell set."""
    if L < 2:
        return
    best = _plen(route, L, d0, D, rw)
    tmp = np.empty(CAP, dtype=np.int64)
    improved = True
    it = 0
    while improved and it < 200:
        improved = False
        it += 1
        for i in range(L - 1):
            for j in range(i + 1, L):
                for k in range(L):
                    tmp[k] = route[k]
                lo = i
                hi = j
                while lo < hi:
                    t = tmp[lo]
                    tmp[lo] = tmp[hi]
                    tmp[hi] = t
                    lo += 1
                    hi -= 1
                nl = _plen(tmp, L, d0, D, rw)
                if nl < best - 1e-12:
                    for k in range(L):
                        route[k] = tmp[k]
                    best = nl
                    improved = True
        for seg in range(1, 4):
            if seg >= L:
                break
            for i in range(L - seg + 1):
                sgm = route[i:i + seg].copy()
                rest = np.empty(L - seg, dtype=np.int64)
                idx = 0
                for k in range(L):
                    if k < i or k >= i + seg:
                        rest[idx] = route[k]
                        idx += 1
                for p in range(L - seg + 1):
                    for rv in range(2):
                        cnt = 0
                        for k in range(p):
                            tmp[cnt] = rest[k]
                            cnt += 1
                        for k in range(seg):
                            if rv == 1:
                                tmp[cnt] = sgm[seg - 1 - k]
                            else:
                                tmp[cnt] = sgm[k]
                            cnt += 1
                        for k in range(p, L - seg):
                            tmp[cnt] = rest[k]
                            cnt += 1
                        nl = _plen(tmp, L, d0, D, rw)
                        if nl < best - 1e-12:
                            for k in range(L):
                                route[k] = tmp[k]
                            best = nl
                            improved = True


@njit(cache=True)
def _build_route(route, L, cand, ncand, num, hk, beta, mu, hcost, d0, D,
                 e_km, e_sweep, h_km, rw=1.0, Hmax=np.inf):
    """Repeat: cheapest insertion, then local optimisation, until nothing fits."""
    while L < CAP - 1:
        L2 = _insert_once(route, L, cand, ncand, num, hk, beta, mu, hcost, d0, D,
                          e_km, e_sweep, h_km, rw, Hmax)
        if L2 == L:
            break
        L = L2
        _local(route, L, d0, D, rw)
    return L


# --------------------------------------------------------------------------- #
# Sortie and route search
# --------------------------------------------------------------------------- #
@dataclass
class Sortie:
    route: np.ndarray
    cont: np.ndarray
    value: float = float("nan")
    gain: float = float("nan")
    loss: float = float("nan")


def _empty_sortie() -> Sortie:
    return Sortie(np.zeros(0, dtype=np.int64), np.zeros((1, NR), dtype=bool), 0.0, 0.0, 0.0)


def _candidates(inst: Instance, s: np.ndarray, e1: np.ndarray):
    ok = np.where((s > 0) & (e1 <= inst.params.battery))[0]
    if ok.size == 0:
        return np.zeros(0, dtype=np.int64)
    order = ok[np.argsort(-s[ok] / e1[ok], kind="stable")][:CAND_TOP]
    return order.astype(np.int64)


def best_sortie(inst: Instance, nlooks, w: float, seed: int, oneway: bool = True, ev=None) -> Sortie:
    """Route search maximising the optimal-stopping value of a sortie at price w, or the value under another rule ev(route, gains)."""
    ev = ev or (lambda r, x: stop_dp(inst, r, x, w))
    p = inst.params
    g = marginal_gain(inst, nlooks)
    s = g - w * inst.h                              # cell score
    d0 = inst.grid.d0
    D = inst.grid.D
    e1 = (1.0 if oneway else 2.0) * p.e_km * d0 + p.e_sweep
    cand = _candidates(inst, s, e1)
    if cand.size == 0:
        return _empty_sortie()
    ncand = cand.size
    hk = float(w) * p.h_km
    routes = []
    for beta, rw in BETAS:
        if rw == 0.0 and not oneway:
            continue
        ec = p.e_km * (1.0 + rw) * d0[cand] + p.e_sweep
        fit = ec <= beta
        if not fit.any():
            continue
        sc = (s[cand] - w * p.h_km * 2.0 * d0[cand]) / ec
        sc = np.where(fit, sc, -np.inf)
        v0 = cand[int(np.argmax(sc))]
        route = np.zeros(CAP, dtype=np.int64)
        route[0] = v0
        L = _build_route(route, 1, cand, ncand, s, hk, float(beta), 0.0, inst.hcost, d0, D,
                         p.e_km, p.e_sweep, p.h_km, rw)
        base = route[:L].copy()
        routes.append(base)
        if rw > 0.0:
            routes.append(base[::-1].copy())

    best_val = 0.0
    best_route = np.zeros(0, dtype=np.int64)
    best_res = None
    for r in routes:
        if r.size == 0:
            continue
        val, G, Lm, cont = ev(r, g[r])
        if val > best_val + 1e-15:
            best_val, best_route, best_res = val, r, (G, Lm, cont)

    if best_route.size:
        rng = np.random.default_rng(seed)
        rw = 1.0 if p.e_km * _plen(best_route, best_route.size, d0, D) + p.e_sweep * best_route.size <= 100.0 else 0.0
        for _ in range(4):                          # improvement rounds
            L = best_route.size
            m = max(1, int(math.ceil(0.3 * L)))
            st = int(rng.integers(0, L - m + 1))
            rest = np.concatenate([best_route[:st], best_route[st + m:]])
            route = np.zeros(CAP, dtype=np.int64)
            route[:rest.size] = rest
            L2 = _build_route(route, rest.size, cand, ncand, s, hk, 100.0, 0.0,
                              inst.hcost, d0, D, p.e_km, p.e_sweep, p.h_km, rw)
            if L2 == 0:
                continue
            r = route[:L2].copy()
            val, G, Lm, cont = ev(r, g[r])
            if val > best_val + 1e-12:
                best_val, best_route, best_res = val, r, (G, Lm, cont)

    if best_route.size == 0:
        return _empty_sortie()
    G, Lm, cont = best_res
    return Sortie(best_route, cont, best_val, G, Lm)


# --------------------------------------------------------------------------- #
# Mission simulator
# --------------------------------------------------------------------------- #
@dataclass
class MissionResult:
    looks: np.ndarray
    found: float          # F(looks) at the end
    hit: float            # probability of finding the person at the true cell
    losses: int
    found_path: np.ndarray  # F after each slot
    lost_weighted: float  # sum over losses of (1 - F before launch)
    sorties: int


def mission(policy, inst: Instance, K: int, T: int, seed: int) -> MissionResult:
    """K drones, T launch slots, one drone in the air at a time. Detection does not stop
    the mission; values are probabilities. Slot t uses rng [seed, t] (common random numbers)."""
    C = inst.C
    looks = np.zeros(C)
    k = int(K)
    losses = 0
    lost_w = 0.0
    fpath = np.zeros(T)
    flown = 0
    for t in range(1, T + 1):
        if k <= 0:
            fpath[t - 1:] = found_mass(inst, looks)
            break
        n = T - t + 1
        F_before = found_mass(inst, looks)
        sortie = policy.plan(looks, k, n)
        if sortie is not None and sortie.route.size:
            rng = np.random.default_rng([int(seed), int(t)])
            comp, lost = fly(inst, sortie.route, sortie.cont, rng)
            looks[comp] += 1.0
            flown += 1
            if lost:
                k -= 1
                losses += 1
                lost_w += 1.0 - F_before
        fpath[t - 1] = found_mass(inst, looks)
    found = float(fpath[-1]) if T > 0 else 0.0
    hit = 0.0
    if inst.true_cell >= 0:
        nt = looks[inst.true_cell]
        hit = float(np.sum(inst.ps * (1.0 - (1.0 - inst.pv) ** nt)))
    return MissionResult(looks, found, hit, losses, fpath, float(lost_w), flown)
