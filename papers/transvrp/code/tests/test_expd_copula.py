"""D3 tests: fitted moments, correlation summaries, Cholesky fallback, rank ties.
Synthetic gamma-copula history only."""
import numpy as np
import pytest
import scipy.stats as st

from transvrp.expa.paths import Paths
from transvrp.expd import copula as C


def _gamma_copula(n, means, cv, corr, seed):
    """Paths-shaped synthetic history: columns = d block then p block (2m columns)."""
    rng = np.random.default_rng(seed)
    L = np.linalg.cholesky(corr)
    z = rng.standard_normal((n, corr.shape[0])) @ L.T
    u = st.norm.cdf(z)
    k = 1.0 / cv ** 2
    X = np.column_stack([st.gamma.ppf(u[:, j], k, scale=means[j] / k) for j in range(len(means))])
    m = len(means) // 2
    return Paths(p=X[:, m:], d=X[:, :m])


def _equicorr(k, rho):
    R = np.full((k, k), rho)
    np.fill_diagonal(R, 1.0)
    return R


# ---------------------------------------------------------------- moments

def test_sample_moments_match_fitted_means_and_cvs_within_2_percent():
    m = 4
    means = np.array([5.0, 3.0, 8.0, 2.0, 4.0, 6.0, 1.5, 7.0])
    hist = _gamma_copula(3000, means, 0.3, _equicorr(2 * m, 0.4), seed=1)
    gen = C.FittedGenerator.fit(hist)
    out = gen.sample(100_000, seed=2)
    X = np.hstack([out.d, out.p])
    sm = X.mean(axis=0)
    scv = X.std(axis=0, ddof=1) / sm
    np.testing.assert_allclose(sm, gen.means, rtol=0.02)
    np.testing.assert_allclose(scv[gen.active], gen.cvs[gen.active], rtol=0.02)


def test_cv_is_clipped_to_range():
    rng = np.random.default_rng(0)
    n = 4000
    # column 0: CV about 0.01 (clipped up to 0.05); column 1: CV about 5 (clipped to 2)
    d = np.column_stack([10 + 0.1 * rng.standard_normal(n), rng.gamma(0.04, 25.0, n)])
    p = np.column_stack([rng.gamma(4.0, 1.0, n), rng.gamma(4.0, 1.0, n)])
    gen = C.FittedGenerator.fit(Paths(p=p, d=d))
    assert gen.cvs[0] == pytest.approx(0.05)
    assert gen.cvs[1] == pytest.approx(2.0)


def test_zero_mean_column_is_constant_zero_in_samples():
    rng = np.random.default_rng(4)
    n = 500
    d = np.column_stack([rng.gamma(4, 1, n), np.zeros(n)])
    p = np.column_stack([rng.gamma(4, 1, n), rng.gamma(4, 1, n)])
    gen = C.FittedGenerator.fit(Paths(p=p, d=d))
    assert not gen.active[1] and gen.active[0]
    out = gen.sample(2000, seed=9)
    assert np.all(out.d[:, 1] == 0.0)
    assert out.d[:, 0].mean() > 0


def test_fit_requires_three_history_paths():
    with pytest.raises(ValueError):
        C.FittedGenerator.fit(Paths(p=np.ones((2, 3)), d=np.ones((2, 3))))


# ---------------------------------------------------------------- dependence summaries

def test_independent_input_gives_rho_near_zero():
    m = 6
    means = np.full(2 * m, 5.0)
    hist = _gamma_copula(5000, means, 0.3, np.eye(2 * m), seed=11)
    gen = C.FittedGenerator.fit(hist)
    assert abs(gen.rho_d) < 0.05
    assert abs(gen.rho_p) < 0.05
    assert abs(gen.rho_pd) < 0.05


def test_strong_dependence_gives_rho_d_above_half():
    m = 6
    means = np.full(2 * m, 5.0)
    hist = _gamma_copula(500, means, 0.3, _equicorr(2 * m, 0.8), seed=12)
    gen = C.FittedGenerator.fit(hist)
    assert gen.rho_d > 0.5
    assert gen.rho_p > 0.5


def test_ledoit_wolf_shrinks_sample_correlation():
    # small n relative to the dimension: the shrunk correlation is smaller in magnitude
    # than the raw correlation of the normal scores.
    import numpy as _np
    m = 4
    means = _np.full(2 * m, 5.0)
    hist = _gamma_copula(40, means, 0.3, _np.eye(2 * m), seed=31)
    gen = C.FittedGenerator.fit(hist)
    X = _np.hstack([hist.d, hist.p])
    n = X.shape[0]
    scores = st.norm.ppf(C._average_ranks(X) / (n + 1.0))
    raw = _np.corrcoef(scores, rowvar=False)
    off = ~_np.eye(2 * m, dtype=bool)
    assert _np.abs(gen.corr[off]).mean() < 0.9 * _np.abs(raw[off]).mean()


def test_fit_uses_average_rank_ties(monkeypatch):
    # discrete (tied) history: the normal scores must come from average ranks, which
    # produce half-integer ranks; plain argsort ranks would be integers only.
    rng = np.random.default_rng(41)
    n, m = 60, 3
    d = rng.integers(1, 4, (n, m)).astype(float)
    p = rng.integers(1, 4, (n, m)).astype(float)
    seen = []
    orig = C._average_ranks

    def spy(A):
        R = orig(A)
        seen.append(R)
        return R

    monkeypatch.setattr(C, "_average_ranks", spy)
    C.FittedGenerator.fit(Paths(p=p, d=d))
    assert seen, "fit must rank the history columns"
    assert any(np.any(R % 1.0 != 0.0) for R in seen)


def test_rho_summary_ignores_constant_columns():
    rng = np.random.default_rng(13)
    n = 800
    base = rng.gamma(4, 1, (n, 3))
    d = np.column_stack([base[:, 0], base[:, 0] * 1.0 + 0.01 * rng.standard_normal(n),
                         np.zeros(n)])
    p = rng.gamma(4, 1, (n, 3))
    gen = C.FittedGenerator.fit(Paths(p=p, d=d))
    # the two active d columns are almost identical, so rho_d is high; the zero column
    # must not drag the mean down (it would contribute 0 entries if counted)
    assert gen.rho_d > 0.9


# ---------------------------------------------------------------- Cholesky fallback

def test_cholesky_fallback_on_singular_matrix():
    S = np.ones((3, 3))            # rank one, not positive definite
    L = C.cholesky_with_jitter(S)
    np.testing.assert_allclose(L @ L.T, S, atol=1e-6)


def test_cholesky_uses_plain_factor_when_positive_definite():
    S = _equicorr(4, 0.3)
    L = C.cholesky_with_jitter(S)
    np.testing.assert_allclose(L, np.linalg.cholesky(S), atol=0)


def test_sample_works_for_degenerate_correlation():
    m = 3
    means = np.full(2 * m, 4.0)
    hist = _gamma_copula(300, means, 0.3, _equicorr(2 * m, 0.5), seed=21)
    gen = C.FittedGenerator.fit(hist)
    gen.corr = np.ones((2 * m, 2 * m))     # force a singular matrix
    out = gen.sample(1000, seed=3)
    assert np.all(np.isfinite(out.d)) and np.all(np.isfinite(out.p))


# ---------------------------------------------------------------- ranks

def test_average_ranks_on_ties():
    A = np.array([[1.0], [1.0], [2.0]])
    np.testing.assert_allclose(C._average_ranks(A).ravel(), [1.5, 1.5, 3.0])


def test_sample_is_reproducible_for_a_seed():
    means = np.full(4, 3.0)
    hist = _gamma_copula(200, means, 0.3, _equicorr(4, 0.2), seed=5)
    gen = C.FittedGenerator.fit(hist)
    a = gen.sample(500, seed=77)
    b = gen.sample(500, seed=77)
    np.testing.assert_array_equal(a.p, b.p)
    np.testing.assert_array_equal(a.d, b.d)
