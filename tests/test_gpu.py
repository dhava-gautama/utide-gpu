"""
GPU-backend tests. These are skipped automatically when CuPy and a working
CUDA device are not available, so the suite still passes on CPU-only machines.
"""

import warnings

import numpy as np
import pytest

from utide import reconstruct, reconstruct_many, solve, solve_many

# Skip the whole module unless CuPy + a device are present.
cp = pytest.importorskip("cupy")
try:
    cp.cuda.runtime.getDeviceCount()
except Exception:  # noqa: BLE001
    pytest.skip("no CUDA device", allow_module_level=True)


CONSTIT = ["M2", "S2", "N2", "K1", "O1", "P1", "Q1", "M4", "M6", "MM", "MF"]
# Float datenum input must be paired with an epoch, otherwise _normalize_time
# interprets the values as datetime64[ms] and collapses the time span.
EPOCH = "2000-01-01"


def _series(nt=2 * 365 * 24, twodim=False, seed=11):
    rng = np.random.default_rng(seed)
    t = np.arange(nt) / 24.0
    fr = {"M2": 1 / 12.42, "S2": 1 / 12.0, "K1": 1 / 23.93, "O1": 1 / 25.82}
    u = (
        np.cos(2 * np.pi * fr["M2"] * 24 * t + 0.3)
        + 0.4 * np.cos(2 * np.pi * fr["S2"] * 24 * t + 1.0)
        + 0.5 * np.cos(2 * np.pi * fr["K1"] * 24 * t + 2.0)
        + 0.1 * rng.standard_normal(nt)
    )
    if twodim:
        v = 0.6 * np.cos(
            2 * np.pi * fr["M2"] * 24 * t + 0.7,
        ) + 0.1 * rng.standard_normal(nt)
        return t, u, v
    return t, u, None


def test_gpu_matches_cpu_1d():
    t, u, _ = _series()
    kw = {
        "lat": 45,
        "constit": CONSTIT,
        "method": "ols",
        "conf_int": "linear",
        "epoch": EPOCH,
        "verbose": False,
    }
    c0 = solve(t, u, **kw)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        c1 = solve(t, u, gpu=True, **kw)
    _assert_no_cpu_fallback(record)
    assert np.allclose(c0["A"], c1["A"], rtol=1e-5, atol=1e-8)
    assert np.allclose(c0["g"], c1["g"], rtol=1e-5, atol=1e-6)
    assert np.allclose(c0["A_ci"], c1["A_ci"], rtol=1e-5, atol=1e-8, equal_nan=True)
    assert np.allclose(c0["g_ci"], c1["g_ci"], rtol=1e-5, atol=1e-6, equal_nan=True)


def test_gpu_matches_cpu_2d():
    t, u, v = _series(twodim=True)
    kw = {
        "lat": 45,
        "constit": CONSTIT,
        "method": "ols",
        "conf_int": "linear",
        "epoch": EPOCH,
        "verbose": False,
    }
    c0 = solve(t, u, v, **kw)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        c1 = solve(t, u, v, gpu=True, **kw)
    _assert_no_cpu_fallback(record)
    assert np.allclose(c0["Lsmaj"], c1["Lsmaj"], rtol=1e-5, atol=1e-8)
    assert np.allclose(c0["g"], c1["g"], rtol=1e-5, atol=1e-6)
    assert np.allclose(
        c0["Lsmaj_ci"],
        c1["Lsmaj_ci"],
        rtol=1e-5,
        atol=1e-8,
        equal_nan=True,
    )
    assert np.allclose(
        c0["Lsmin_ci"],
        c1["Lsmin_ci"],
        rtol=1e-5,
        atol=1e-8,
        equal_nan=True,
    )
    assert np.allclose(c0["g_ci"], c1["g_ci"], rtol=1e-5, atol=1e-6, equal_nan=True)
    assert np.allclose(
        c0["theta_ci"],
        c1["theta_ci"],
        rtol=1e-5,
        atol=1e-6,
        equal_nan=True,
    )
    assert np.array_equal(np.isfinite(c0["Lsmaj_ci"]), np.isfinite(c1["Lsmaj_ci"]))


def test_gpu_single_precision_runs_and_is_close():
    # Mixed-precision (FP32) path should run and stay within a few digits on
    # the constituents that carry real signal (near-zero/noise constituents
    # are meaningless in FP32 and may also reorder).
    t, u, _ = _series()
    kw = {
        "lat": 45,
        "constit": CONSTIT,
        "method": "ols",
        "conf_int": "none",
        "epoch": EPOCH,
        "verbose": False,
    }
    c0 = solve(t, u, **kw)
    c1 = solve(t, u, gpu=True, gpu_precision="single", **kw)
    order = [list(c1["name"]).index(n) for n in c0["name"]]
    A0, A1 = c0["A"], c1["A"][order]
    g0, g1 = c0["g"], c1["g"][order]
    big = A0 > 0.05
    assert np.allclose(A0[big], A1[big], rtol=5e-3, atol=1e-4)
    dg = (g0[big] - g1[big] + 180) % 360 - 180
    assert np.allclose(dg, 0, atol=0.1)


def test_gpu_robust_matches_cpu():
    # Robust IRLS runs entirely on the device and must match the CPU result.
    rng = np.random.default_rng(3)
    t, u, _ = _series()
    u = u.copy()
    idx = rng.choice(len(u), 30, replace=False)
    u[idx] += rng.uniform(-5, 5, 30)  # outliers for the robust weights to act on
    kw = {
        "lat": 45,
        "constit": CONSTIT,
        "method": "robust",
        "conf_int": "none",
        "epoch": EPOCH,
        "verbose": False,
    }
    c0 = solve(t, u, **kw)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        c1 = solve(t, u, gpu=True, **kw)
    _assert_no_cpu_fallback(record)
    order = [list(c1["name"]).index(n) for n in c0["name"]]
    big = c0["A"] > 0.05
    assert c0["rf"].iterations == c1["rf"].iterations
    assert np.allclose(c0["A"][big], c1["A"][order][big], rtol=1e-4, atol=1e-6)


def test_gpu_complete_ols_none_matches_cpu():
    """Default nodal+trend, conf_int=none: fused FUV Gram vs CPU, epoch A at 1e-10."""
    t, u, _ = _series()
    kw = {
        "lat": 45,
        "constit": ["M2", "S2", "N2", "K2", "K1", "O1", "P1", "Q1"],
        "method": "ols",
        "conf_int": "none",
        "trend": True,
        "nodal": True,
        "epoch": EPOCH,
        "verbose": False,
    }
    c0 = solve(t, u, **kw)
    c1 = solve(t, u, gpu=True, **kw)
    order = [list(c1["name"]).index(n) for n in c0["name"]]
    assert np.allclose(c0["A"], c1["A"][order], rtol=1e-10, atol=1e-12)
    dg = (c0["g"] - c1["g"][order] + 180) % 360 - 180
    assert np.allclose(dg, 0, atol=1e-8)


def test_gpu_nodal_none_matches_cpu():
    # Same epoch as other GPU tests: undated float days since 0 blow up the
    # design matrix scale (large Greenwich arguments) and amplify CuPy vs NumPy
    # lstsq noise; basis parity is still checked in test_harmonics_xp_parity.
    t, u, _ = _series()
    kw = {
        "lat": 45,
        "constit": CONSTIT,
        "method": "ols",
        "conf_int": "none",
        "nodal": False,
        "epoch": EPOCH,
        "verbose": False,
    }
    c0 = solve(t, u, **kw)
    c1 = solve(t, u, gpu=True, **kw)
    order = [list(c1["name"]).index(n) for n in c0["name"]]
    assert np.allclose(c0["A"], c1["A"][order], rtol=1e-10, atol=1e-12)


def test_gpu_infer_matches_cpu():
    from utide import make_infer_config

    t, u, _ = _series()
    infer = make_infer_config(
        table=[("S2", "M2", 0.4, 10.0)],
    )
    kw = {
        "lat": 45,
        "constit": ["M2", "K1", "O1"],
        "method": "ols",
        "conf_int": "none",
        "infer": infer,
        "epoch": EPOCH,
        "verbose": False,
    }
    t10, u10 = t[: 24 * 10], u[: 24 * 10]
    c0 = solve(t10, u10, **kw)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        c1 = solve(t10, u10, gpu=True, **kw)
    fallback = [
        w
        for w in record
        if issubclass(w.category, UserWarning) and "CPU fallback" in str(w.message)
    ]
    assert not fallback
    order = [list(c1["name"]).index(n) for n in c0["name"]]
    assert np.allclose(c0["A"], c1["A"][order], rtol=1e-10, atol=1e-12)


def test_gpu_prefilt_halves_m2_matches_cpu():
    """Lockstep A-by-name: flat PreFilt P=2 halves fitted M2 on GPU and CPU."""
    t, u, _ = _series(nt=24 * 40)
    # Flat P=2 scales basis ×2 → fitted A halves (incl. M2).
    prefilt = {
        "P": np.array([2.0, 2.0], dtype=float),
        "frq": np.array([0.0, 1.0], dtype=float),
        "rng": np.array([0.01, 100.0], dtype=float),
    }
    kw = {
        "lat": 45,
        "constit": ["M2", "S2"],
        "method": "ols",
        "conf_int": "none",
        "trend": False,
        "epoch": EPOCH,
        "verbose": False,
        "prefilt": prefilt,
    }
    c0 = solve(t, u, **kw)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        c1 = solve(t, u, gpu=True, **kw)
    _assert_no_cpu_fallback(record)
    by0 = {n: float(a) for n, a in zip(c0.name, c0.A, strict=False)}
    by1 = {n: float(a) for n, a in zip(c1.name, c1.A, strict=False)}
    for name in by0:
        assert by1[name] == pytest.approx(by0[name], rel=1e-10, abs=1e-12)
    c_raw = solve(t, u, **{k: v for k, v in kw.items() if k != "prefilt"})
    by_raw = {n: float(a) for n, a in zip(c_raw.name, c_raw.A, strict=False)}
    assert by0["M2"] == pytest.approx(by_raw["M2"] / 2.0, rel=1e-6)


def test_gpu_reconstruct_matches_cpu():
    t, u, _ = _series()
    coef = solve(
        t,
        u,
        lat=45,
        constit=CONSTIT,
        method="ols",
        conf_int="linear",
        epoch=EPOCH,
        verbose=False,
    )
    a = reconstruct(t, coef, epoch=EPOCH, verbose=False)
    b = reconstruct(t, coef, epoch=EPOCH, gpu=True, verbose=False)
    assert np.allclose(a.h, b.h, rtol=1e-5, atol=1e-6, equal_nan=True)


def test_gpu_reconstruct_many():
    t, u, _ = _series()
    X = np.column_stack([u, 0.7 * u, 1.3 * u])
    om = solve_many(t, X, lat=45, constit=CONSTIT, gpu=True, epoch=EPOCH, verbose=False)
    Hc = reconstruct_many(t, om, epoch=EPOCH, gpu=False)
    Hg = reconstruct_many(t, om, epoch=EPOCH, gpu=True)
    assert Hg.shape == (len(t), 3)
    assert np.allclose(Hc, Hg, rtol=1e-4, atol=1e-5)


def test_solve_many_gappy():
    # Per-series gaps: each series solved on its own valid samples, matching a
    # per-series solve; all-NaN series come back NaN.
    rng = np.random.default_rng(5)
    t, u, _ = _series()
    S = 4
    X = np.column_stack([(0.5 + 0.3 * i) * u for i in range(S)])
    X = X + 0.05 * rng.standard_normal(X.shape)
    for s in range(S):
        X[rng.choice(len(t), len(t) // 5, replace=False), s] = np.nan
    om = solve_many(t, X, lat=45, constit=CONSTIT, gpu=True, epoch=EPOCH, verbose=False)
    for s in range(S):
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
        big = c["A"] > 0.05
        assert np.allclose(c["A"][big], om.A[order, s][big], rtol=1e-4, atol=1e-6)
    Xn = X.copy()
    Xn[:, 0] = np.nan
    om2 = solve_many(
        t,
        Xn,
        lat=45,
        constit=CONSTIT,
        gpu=True,
        epoch=EPOCH,
        verbose=False,
    )
    assert np.all(np.isnan(om2.A[:, 0]))


def test_solve_many_chunked_matches_unchunked():
    # Forcing a small chunk size must give the same result as one big solve.
    rng = np.random.default_rng(7)
    t, u, _ = _series()
    X = np.column_stack([(0.5 + 0.2 * i) * u for i in range(20)])
    X = X + 0.05 * rng.standard_normal(X.shape)
    kw = {"lat": 45, "constit": CONSTIT, "gpu": True, "epoch": EPOCH, "verbose": False}
    a = solve_many(t, X, **kw)
    b = solve_many(t, X, chunk_size=3, **kw)  # 20 series -> 7 chunks
    assert np.allclose(a.A, b.A, rtol=1e-6, atol=1e-8, equal_nan=True)
    assert np.allclose(a.g, b.g, rtol=1e-6, atol=1e-8, equal_nan=True)


def test_solve_many_matches_solve():
    t, u, _ = _series()
    X = np.column_stack([u, 0.7 * u, 1.3 * u])
    om = solve_many(t, X, lat=45, constit=CONSTIT, gpu=True, epoch=EPOCH, verbose=False)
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
    order = [list(om.name).index(n) for n in c["name"]]
    assert np.allclose(c["A"], om.A[order, 0], rtol=1e-5, atol=1e-8)
    # phase wrapped difference
    dg = (c["g"] - om.g[order, 0] + 180) % 360 - 180
    assert np.allclose(dg, 0, atol=1e-4)


EIGHT = ["M2", "S2", "N2", "K2", "K1", "O1", "P1", "Q1"]


def test_gpu_ols_ne_8tide_matches_cpu():
    """GPU Gram NE vs CPU QR lstsq: FP64 A at 1e-10 with epoch (8 tides + trend)."""
    t, u, _ = _series()
    kw = {
        "lat": 45,
        "constit": EIGHT,
        "method": "ols",
        "conf_int": "none",
        "trend": True,
        "nodal": True,
        "epoch": EPOCH,
        "verbose": False,
    }
    c0 = solve(t, u, **kw)
    c1 = solve(t, u, gpu=True, **kw)
    order = [list(c1["name"]).index(n) for n in c0["name"]]
    assert np.allclose(c0["A"], c1["A"][order], rtol=1e-10, atol=1e-12)


def test_solve_many_gpu_ne_matches_cpu_8tide():
    t, u, _ = _series()
    X = np.column_stack([u, 0.7 * u, 1.3 * u])
    kw = {
        "lat": 45,
        "constit": EIGHT,
        "epoch": EPOCH,
        "verbose": False,
        "conf_int": "none",
    }
    cpu = solve_many(t, X, gpu=False, solver="lstsq", **kw)
    gpu = solve_many(t, X, gpu=True, **kw)
    order = [list(gpu.name).index(n) for n in cpu.name]
    assert np.allclose(cpu.A, gpu.A[order], rtol=1e-10, atol=1e-12)


def _assert_no_cpu_fallback(record):
    fallback = [
        w
        for w in record
        if issubclass(w.category, UserWarning) and "CPU fallback" in str(w.message)
    ]
    assert not fallback


def test_gpu_mc_n_finite_no_fallback():
    t, u, _ = _series(nt=24 * 21)
    kw = {
        "lat": 45,
        "constit": ["M2", "S2", "K1", "O1"],
        "method": "ols",
        "conf_int": "MC",
        "MC_n": 20,
        "epoch": EPOCH,
        "verbose": False,
    }
    c0 = solve(t, u, gpu=False, **kw)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        c1 = solve(t, u, gpu=True, **kw)
    _assert_no_cpu_fallback(record)
    order = [list(c1["name"]).index(n) for n in c0["name"]]
    assert np.allclose(c0["A"], c1["A"][order], rtol=1e-8, atol=1e-10)
    assert np.all(np.isfinite(c1["A_ci"]))


def test_gpu_solve_many_mc_and_white():
    t, u, _ = _series(nt=24 * 16)
    X = np.column_stack([u, 0.8 * u])
    kw = {
        "lat": 45,
        "constit": ["M2", "S2", "K1", "O1"],
        "epoch": EPOCH,
        "verbose": False,
        "MC_n": 20,
    }
    cpu = solve_many(t, X, gpu=False, conf_int="MC", **kw)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        gpu = solve_many(t, X, gpu=True, conf_int="MC", **kw)
    _assert_no_cpu_fallback(record)
    order = [list(gpu.name).index(n) for n in cpu.name]
    assert np.allclose(cpu.A, gpu.A[order], rtol=1e-8, atol=1e-10)
    assert np.all(np.isfinite(gpu.A_ci))

    kw_w = {
        "lat": 45,
        "constit": ["M2", "S2", "K1", "O1"],
        "epoch": EPOCH,
        "verbose": False,
        "conf_int": "linear",
        "white": True,
    }
    cpu_w = solve_many(t, X, gpu=False, **kw_w)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        gpu_w = solve_many(t, X, gpu=True, **kw_w)
    _assert_no_cpu_fallback(record)
    order = [list(gpu_w.name).index(n) for n in cpu_w.name]
    assert np.allclose(cpu_w.A, gpu_w.A[order], rtol=1e-8, atol=1e-10)
    assert np.allclose(cpu_w.A_ci, gpu_w.A_ci[order], rtol=0.05, atol=1e-4)


def test_gpu_infer_linear_and_mc_1d_2d():
    from utide import make_infer_config
    from utide.utilities import Bunch

    t, u, v = _series(nt=24 * 16, twodim=True)
    infer = make_infer_config(table=[("S2", "M2", 0.4, 10.0)])
    kw = {
        "lat": 45,
        "constit": ["M2", "K1", "O1"],
        "infer": infer,
        "epoch": EPOCH,
        "verbose": False,
    }
    c0 = solve(t, u, gpu=False, conf_int="linear", **kw)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        c1 = solve(t, u, gpu=True, conf_int="linear", **kw)
    _assert_no_cpu_fallback(record)
    order = [list(c1["name"]).index(n) for n in c0["name"]]
    assert np.allclose(c0["A"], c1["A"][order], rtol=1e-8, atol=1e-10)
    assert np.allclose(c0["A_ci"], c1["A_ci"][order], rtol=1e-5, atol=1e-8)
    assert np.allclose(c0["g_ci"], c1["g_ci"][order], rtol=1e-5, atol=1e-6)

    X = np.column_stack([u, 0.9 * u])
    om0 = solve_many(t, X, gpu=False, conf_int="MC", MC_n=20, **kw)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        om1 = solve_many(t, X, gpu=True, conf_int="MC", MC_n=20, **kw)
    _assert_no_cpu_fallback(record)
    order = [list(om1.name).index(n) for n in om0.name]
    assert np.allclose(om0.A, om1.A[order], rtol=1e-8, atol=1e-10)
    assert np.all(np.isfinite(om1.A_ci))

    infer2 = Bunch(
        inferred_names=("S2",),
        reference_names=("M2",),
        amp_ratios=(0.4, 0.35),
        phase_offsets=(5.0, 4.0),
        approximate=False,
    )
    kw2 = {
        "lat": 10,
        "constit": ["M2", "K1", "O1"],
        "infer": infer2,
        "conf_int": "MC",
        "MC_n": 20,
        "epoch": EPOCH,
        "verbose": False,
    }
    U = np.column_stack([u, 0.8 * u])
    V = np.column_stack([v, 0.8 * v])
    cpu2 = solve_many(t, U, V, gpu=False, **kw2)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        gpu2 = solve_many(t, U, V, gpu=True, **kw2)
    _assert_no_cpu_fallback(record)
    assert np.all(np.isfinite(gpu2.Lsmaj_ci))
    order = [list(gpu2.name).index(n) for n in cpu2.name]
    assert np.allclose(cpu2.Lsmaj, gpu2.Lsmaj[order], rtol=1e-7, atol=1e-9)


def test_gpu_shallow_and_reconstruct_constit():
    t, u, _ = _series(nt=24 * 30)
    kw = {
        "lat": 45,
        "constit": ["M2", "S2"],
        "shallow": ("M4",),
        "conf_int": "none",
        "epoch": EPOCH,
        "verbose": False,
    }
    c0 = solve(t, u, gpu=False, **kw)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        c1 = solve(t, u, gpu=True, **kw)
    _assert_no_cpu_fallback(record)
    assert "M4" in list(c1.name)
    order = [list(c1["name"]).index(n) for n in c0["name"]]
    assert np.allclose(c0["A"], c1["A"][order], rtol=1e-8, atol=1e-10)

    X = np.column_stack([u, 1.1 * u])
    om = solve_many(t, X, gpu=True, **kw)
    assert "M4" in list(om.name)
    Hc = reconstruct_many(
        t,
        om,
        epoch=EPOCH,
        gpu=False,
        constit=["M2"],
        min_SNR=0,
        min_PE=0,
    )
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        Hg = reconstruct_many(
            t,
            om,
            epoch=EPOCH,
            gpu=True,
            constit=["M2"],
            min_SNR=0,
            min_PE=0,
        )
    _assert_no_cpu_fallback(record)
    assert np.allclose(Hc, Hg, rtol=1e-4, atol=1e-5)

    om_ci = solve_many(
        t,
        X,
        lat=45,
        constit=["M2", "S2", "K1"],
        gpu=True,
        epoch=EPOCH,
        verbose=False,
        conf_int="linear",
    )
    Hc_pe = reconstruct_many(t, om_ci, epoch=EPOCH, gpu=False, min_SNR=0, min_PE=5)
    Hg_pe = reconstruct_many(t, om_ci, epoch=EPOCH, gpu=True, min_SNR=0, min_PE=5)
    assert np.allclose(Hc_pe, Hg_pe, rtol=1e-4, atol=1e-5)
    Hc_snr = reconstruct_many(t, om_ci, epoch=EPOCH, gpu=False, min_SNR=2, min_PE=0)
    Hg_snr = reconstruct_many(t, om_ci, epoch=EPOCH, gpu=True, min_SNR=2, min_PE=0)
    assert np.allclose(Hc_snr, Hg_snr, rtol=1e-4, atol=1e-5)


def test_gpu_solve_many_robust_matches_cpu():
    rng = np.random.default_rng(3)
    t, u, _ = _series(nt=24 * 30)
    u = u.copy()
    idx = rng.choice(len(u), 20, replace=False)
    u[idx] += rng.uniform(-5, 5, 20)
    X = np.column_stack([u, 0.9 * u])
    kw = {
        "lat": 45,
        "constit": ["M2", "S2", "K1", "O1"],
        "method": "robust",
        "conf_int": "none",
        "epoch": EPOCH,
        "verbose": False,
    }
    cpu = solve_many(t, X, gpu=False, **kw)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        gpu = solve_many(t, X, gpu=True, **kw)
    _assert_no_cpu_fallback(record)
    order = [list(gpu.name).index(n) for n in cpu.name]
    assert np.allclose(cpu.A, gpu.A[order], rtol=1e-4, atol=1e-6)


def test_gpu_gappy_modes_match_cpu():
    rng = np.random.default_rng(5)
    t, u, _ = _series(nt=24 * 21)
    X = np.column_stack([(0.5 + 0.3 * i) * u for i in range(3)])
    X = X + 0.05 * rng.standard_normal(X.shape)
    for s in range(3):
        X[rng.choice(len(t), len(t) // 5, replace=False), s] = np.nan
    kw = {
        "lat": 45,
        "constit": ["M2", "S2", "K1", "O1"],
        "epoch": EPOCH,
        "verbose": False,
    }
    for mode in ("ne", "group", "auto"):
        cpu = solve_many(t, X, gpu=False, gappy=mode, **kw)
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            gpu = solve_many(t, X, gpu=True, gappy=mode, **kw)
        _assert_no_cpu_fallback(record)
        order = [list(gpu.name).index(n) for n in cpu.name]
        assert np.allclose(cpu.A, gpu.A[order], rtol=1e-6, atol=1e-8, equal_nan=True)


def test_gpu_solve_many_order_constit():
    t, u, _ = _series(nt=24 * 21)
    X = np.column_stack([u, 0.9 * u])
    kw = {
        "lat": 45,
        "constit": ["S2", "M2", "O1", "K1"],
        "epoch": EPOCH,
        "verbose": False,
        "conf_int": "none",
    }
    cpu_f = solve_many(t, X, gpu=False, order_constit="frequency", **kw)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        gpu_f = solve_many(t, X, gpu=True, order_constit="frequency", **kw)
    _assert_no_cpu_fallback(record)
    assert list(gpu_f.name) == list(cpu_f.name)
    assert list(gpu_f.name) == list(np.asarray(gpu_f.name)[np.argsort(gpu_f.frq)])
    assert np.allclose(cpu_f.A, gpu_f.A, rtol=1e-8, atol=1e-10)

    named = ["M2", "S2", "K1", "O1"]
    cpu_n = solve_many(t, X, gpu=False, order_constit=named, **kw)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        gpu_n = solve_many(t, X, gpu=True, order_constit=named, **kw)
    _assert_no_cpu_fallback(record)
    assert list(gpu_n.name) == named
    assert np.allclose(cpu_n.A, gpu_n.A, rtol=1e-8, atol=1e-10)

    cpu_pe = solve_many(t, X, gpu=False, order_constit="PE", **kw)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        gpu_pe = solve_many(t, X, gpu=True, order_constit="PE", **kw)
    _assert_no_cpu_fallback(record)
    assert list(gpu_pe.name) == list(cpu_pe.name)
    assert np.allclose(cpu_pe.A, gpu_pe.A, rtol=1e-8, atol=1e-10)


def test_gpu_solve_many_linear_ci_1d_2d_matches_cpu():
    t, u, v = _series(nt=24 * 21, twodim=True)
    X = np.column_stack([u, 0.85 * u])
    kw = {
        "lat": 45,
        "constit": ["M2", "S2", "K1", "O1"],
        "epoch": EPOCH,
        "verbose": False,
        "conf_int": "linear",
    }
    cpu = solve_many(t, X, gpu=False, **kw)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        gpu = solve_many(t, X, gpu=True, **kw)
    _assert_no_cpu_fallback(record)
    order = [list(gpu.name).index(n) for n in cpu.name]
    assert np.allclose(cpu.A_ci, gpu.A_ci[order], rtol=1e-5, atol=1e-8)
    assert np.allclose(cpu.g_ci, gpu.g_ci[order], rtol=1e-5, atol=1e-6)

    U = np.column_stack([u, 0.9 * u])
    V = np.column_stack([v, 0.9 * v])
    cpu2 = solve_many(t, U, V, gpu=False, **kw)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        gpu2 = solve_many(t, U, V, gpu=True, **kw)
    _assert_no_cpu_fallback(record)
    order = [list(gpu2.name).index(n) for n in cpu2.name]
    assert np.allclose(
        cpu2.Lsmaj_ci,
        gpu2.Lsmaj_ci[order],
        rtol=1e-5,
        atol=1e-8,
        equal_nan=True,
    )
    assert np.allclose(
        cpu2.g_ci,
        gpu2.g_ci[order],
        rtol=1e-5,
        atol=1e-6,
        equal_nan=True,
    )
    assert np.array_equal(np.isfinite(cpu2.Lsmaj_ci), np.isfinite(gpu2.Lsmaj_ci[order]))
