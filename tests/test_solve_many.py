"""CPU tests for solve_many (no GPU required)."""

import numpy as np
import pytest

from utide import reconstruct, reconstruct_many, solve, solve_many
from utide._backend import gpu_available

EPOCH = "2000-01-01"
CONSTIT = ["M2", "S2", "N2", "K1", "O1", "P1", "Q1", "M4"]


def _series(nt=2 * 365 * 24, seed=11):
    rng = np.random.default_rng(seed)
    t = np.arange(nt) / 24.0
    fr = {"M2": 1 / 12.42, "S2": 1 / 12.0, "K1": 1 / 23.93, "O1": 1 / 25.82}
    u = (
        np.cos(2 * np.pi * fr["M2"] * 24 * t + 0.3)
        + 0.4 * np.cos(2 * np.pi * fr["S2"] * 24 * t + 1.0)
        + 0.5 * np.cos(2 * np.pi * fr["K1"] * 24 * t + 2.0)
        + 0.3 * np.cos(2 * np.pi * fr["O1"] * 24 * t)
        + 0.1 * rng.standard_normal(nt)
    )
    return t, u


def test_solve_many_cpu_matches_solve():
    t, u = _series()
    X = np.column_stack([u, 0.7 * u, 1.3 * u])
    om = solve_many(
        t,
        X,
        lat=45,
        constit=CONSTIT,
        gpu=False,
        epoch=EPOCH,
        verbose=False,
    )
    for s in range(3):
        c = solve(
            t,
            X[:, s],
            lat=45,
            constit=CONSTIT,
            method="ols",
            conf_int="none",
            epoch=EPOCH,
            verbose=False,
        )
        order = [list(om.name).index(n) for n in c["name"]]
        assert np.allclose(c["A"], om.A[order, s], rtol=1e-5, atol=1e-8)


def test_solve_many_solver_equivalence():
    # normal-equations (auto) must match lstsq on a well-conditioned design.
    rng = np.random.default_rng(2)
    t, u = _series()
    X = np.column_stack([(0.5 + 0.2 * i) * u for i in range(8)])
    X = X + 0.05 * rng.standard_normal(X.shape)
    kw = {"lat": 45, "constit": CONSTIT, "gpu": False, "epoch": EPOCH, "verbose": False}
    a = solve_many(t, X, solver="normal", **kw)
    b = solve_many(t, X, solver="lstsq", **kw)
    assert np.allclose(a.A, b.A, rtol=1e-6, atol=1e-8)
    assert np.allclose(a.g, b.g, rtol=1e-6, atol=1e-8)


def test_solve_many_cpu_gappy():
    rng = np.random.default_rng(5)
    t, u = _series()
    X = np.column_stack([(0.5 + 0.3 * i) * u for i in range(4)])
    X = X + 0.05 * rng.standard_normal(X.shape)
    for s in range(4):
        X[rng.choice(len(t), len(t) // 5, replace=False), s] = np.nan
    om = solve_many(
        t,
        X,
        lat=45,
        constit=CONSTIT,
        gpu=False,
        epoch=EPOCH,
        verbose=False,
    )
    for s in range(4):
        c = solve(
            t,
            X[:, s],
            lat=45,
            constit=CONSTIT,
            method="ols",
            conf_int="none",
            epoch=EPOCH,
            verbose=False,
        )
        order = [list(om.name).index(n) for n in c["name"]]
        assert np.allclose(c["A"], om.A[order, s], rtol=1e-5, atol=1e-8)
    Xn = X.copy()
    Xn[:, 0] = np.nan
    om2 = solve_many(
        t,
        Xn,
        lat=45,
        constit=CONSTIT,
        gpu=False,
        epoch=EPOCH,
        verbose=False,
    )
    assert np.all(np.isnan(om2.A[:, 0]))


def test_solve_many_gappy_modes_match():
    rng = np.random.default_rng(5)
    t, u = _series(nt=24 * 30)
    X = np.column_stack([(0.5 + 0.3 * i) * u for i in range(3)])
    X = X + 0.05 * rng.standard_normal(X.shape)
    for s in range(3):
        X[rng.choice(len(t), len(t) // 5, replace=False), s] = np.nan
    kw = {"lat": 45, "constit": CONSTIT, "gpu": False, "epoch": EPOCH, "verbose": False}
    grouped = solve_many(t, X, gappy="group", **kw)
    ne = solve_many(t, X, gappy="ne", **kw)
    auto = solve_many(t, X, gappy="auto", **kw)
    assert np.allclose(grouped.A, ne.A, rtol=1e-5, atol=1e-8, equal_nan=True)
    assert np.allclose(grouped.A, auto.A, rtol=1e-5, atol=1e-8, equal_nan=True)


def test_reconstruct_many_matches_reconstruct():
    t, u = _series()
    X = np.column_stack([u, 0.7 * u, 1.3 * u])
    om = solve_many(
        t,
        X,
        lat=45,
        constit=CONSTIT,
        gpu=False,
        epoch=EPOCH,
        verbose=False,
    )
    H = reconstruct_many(t, om, epoch=EPOCH, gpu=False)
    assert H.shape == (len(t), 3)
    # series 0 must match a per-series solve + reconstruct
    c = solve(
        t,
        u,
        lat=45,
        constit=CONSTIT,
        method="ols",
        conf_int="none",
        epoch=EPOCH,
        verbose=False,
    )
    tide = reconstruct(t, c, epoch=EPOCH, min_SNR=0, verbose=False)
    assert np.allclose(H[:, 0], tide.h, rtol=1e-6, atol=1e-8)


def test_solve_many_per_station_lat():
    # An array of latitudes groups series into bands; each must match a
    # per-series solve at its own latitude.
    t, u = _series()
    lats = np.array([20.0, 40.0, 60.0])
    X = np.column_stack([u, 0.9 * u, 1.1 * u])
    om = solve_many(
        t,
        X,
        lat=lats,
        constit=CONSTIT,
        gpu=False,
        epoch=EPOCH,
        verbose=False,
    )
    for s in range(3):
        c = solve(
            t,
            X[:, s],
            lat=float(lats[s]),
            constit=CONSTIT,
            method="ols",
            conf_int="none",
            epoch=EPOCH,
            verbose=False,
        )
        order = [list(om.name).index(n) for n in c["name"]]
        assert np.allclose(c["A"], om.A[order, s], rtol=1e-8, atol=1e-10)


def test_solve_many_linear_ci_matches_solve():
    t, u = _series()
    X = u[:, np.newaxis]
    om = solve_many(
        t,
        X,
        lat=45,
        constit=CONSTIT,
        gpu=False,
        epoch=EPOCH,
        verbose=False,
        conf_int="linear",
    )
    c = solve(
        t,
        u,
        lat=45,
        constit=CONSTIT,
        method="ols",
        conf_int="linear",
        epoch=EPOCH,
        verbose=False,
    )
    order = [list(om.name).index(n) for n in c.name]
    np.testing.assert_allclose(
        om.A_ci[order, 0],
        c.A_ci,
        rtol=1e-4,
        atol=1e-8,
        equal_nan=True,
    )
    np.testing.assert_allclose(
        om.g_ci[order, 0],
        c.g_ci,
        rtol=1e-4,
        atol=1e-6,
        equal_nan=True,
    )


def test_solve_many_linear_ci_white_matches_solve():
    t, u = _series()
    X = u[:, np.newaxis]
    om = solve_many(
        t,
        X,
        lat=45,
        constit=CONSTIT,
        gpu=False,
        epoch=EPOCH,
        verbose=False,
        conf_int="linear",
        white=True,
    )
    c = solve(
        t,
        u,
        lat=45,
        constit=CONSTIT,
        method="ols",
        conf_int="linear",
        epoch=EPOCH,
        verbose=False,
        white=True,
    )
    order = [list(om.name).index(n) for n in c.name]
    np.testing.assert_allclose(
        om.A_ci[order, 0],
        c.A_ci,
        rtol=1e-4,
        atol=1e-8,
        equal_nan=True,
    )
    np.testing.assert_allclose(
        om.g_ci[order, 0],
        c.g_ci,
        rtol=1e-4,
        atol=1e-6,
        equal_nan=True,
    )


def test_solve_many_conf_int_default_unchanged():
    t, u = _series()
    X = np.column_stack([u, 0.8 * u])
    base = solve_many(
        t,
        X,
        lat=45,
        constit=CONSTIT,
        gpu=False,
        epoch=EPOCH,
        verbose=False,
    )
    assert "A_ci" not in base
    om = solve_many(
        t,
        X,
        lat=45,
        constit=CONSTIT,
        gpu=False,
        epoch=EPOCH,
        verbose=False,
        conf_int="none",
    )
    assert "A_ci" not in om
    np.testing.assert_allclose(base.A, om.A)


def test_solve_many_2d():
    t, u = _series()
    v = 0.5 * np.roll(u, 13)
    U = np.column_stack([u, 0.8 * u])
    V = np.column_stack([v, 0.8 * v])
    om = solve_many(
        t,
        U,
        V,
        lat=45,
        constit=CONSTIT,
        gpu=False,
        epoch=EPOCH,
        verbose=False,
    )
    c = solve(
        t,
        u,
        v,
        lat=45,
        constit=CONSTIT,
        method="ols",
        conf_int="none",
        epoch=EPOCH,
        verbose=False,
    )
    order = [list(om.name).index(n) for n in c["name"]]
    assert np.allclose(c["Lsmaj"], om.Lsmaj[order, 0], rtol=1e-5, atol=1e-8)


def test_solve_many_robust_matches_solve():
    t, u = _series(nt=24 * 40)
    noisy = u.copy()
    noisy[:8] = 12.0
    noisy[-8:] = -12.0
    X = np.column_stack([noisy, 0.8 * noisy])
    kw = {
        "lat": 45,
        "constit": ["M2", "S2", "K1", "O1"],
        "epoch": EPOCH,
        "verbose": False,
        "method": "robust",
        "conf_int": "none",
        "trend": False,
        "nodal": False,
        "phase": "raw",
    }
    om = solve_many(t, X, gpu=False, **kw)
    c = solve(t, X[:, 0], gpu=False, **kw)
    order = [list(om.name).index(n) for n in c["name"]]
    assert np.allclose(c["A"], om.A[order, 0], rtol=1e-5, atol=1e-7)
    assert om.weights.shape == X.shape
    assert om.weights[:8, 0].mean() < 0.2


def test_solve_many_robust_linear_ci_finite():
    t, u = _series(nt=24 * 21)
    X = np.column_stack([u, 1.1 * u])
    om = solve_many(
        t,
        X,
        lat=45,
        constit=["M2", "S2", "K1"],
        gpu=False,
        epoch=EPOCH,
        verbose=False,
        method="robust",
        conf_int="linear",
    )
    assert np.isfinite(om.A_ci).all()
    assert om.A_ci.shape == om.A.shape


def test_solve_many_order_constit_frequency():
    t, u = _series(nt=24 * 21)
    X = np.column_stack([u, 0.9 * u])
    kw = {
        "lat": 45,
        "constit": ["S2", "M2", "O1", "K1"],
        "epoch": EPOCH,
        "verbose": False,
        "gpu": False,
        "conf_int": "none",
    }
    om_f = solve_many(t, X, order_constit="frequency", **kw)
    assert list(om_f.name) == list(np.asarray(om_f.name)[np.argsort(om_f.frq)])
    om_named = solve_many(t, X, order_constit=["M2", "S2", "K1", "O1"], **kw)
    assert list(om_named.name) == ["M2", "S2", "K1", "O1"]
    om_pe = solve_many(t, X, order_constit="PE", **kw)
    c = solve(
        t,
        X[:, 0],
        lat=45,
        constit=kw["constit"],
        epoch=EPOCH,
        verbose=False,
        conf_int="none",
        order_constit="PE",
    )
    order = [list(om_pe.name).index(n) for n in c["name"]]
    assert np.allclose(c["A"], om_pe.A[order, 0], rtol=1e-5, atol=1e-8)


@pytest.mark.skipif(not gpu_available(), reason="CuPy/CUDA not available")
def test_solve_many_gpu_linear_ci_matches_cpu():
    t, u = _series(nt=24 * 16)
    X = np.column_stack([u, 0.8 * u])
    kw = {
        "lat": 45,
        "constit": CONSTIT,
        "epoch": EPOCH,
        "verbose": False,
        "conf_int": "linear",
    }
    cpu = solve_many(t, X, gpu=False, **kw)
    gpu = solve_many(t, X, gpu=True, **kw)
    order = [list(gpu.name).index(n) for n in cpu.name]
    np.testing.assert_allclose(cpu.A_ci, gpu.A_ci[order], rtol=1e-5, atol=1e-8)
    np.testing.assert_allclose(cpu.g_ci, gpu.g_ci[order], rtol=1e-5, atol=1e-6)
