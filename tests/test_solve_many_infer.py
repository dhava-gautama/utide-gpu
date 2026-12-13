"""solve_many infer= parity with per-series solve."""

import warnings

import numpy as np
import pytest

from utide import make_infer_config, solve, solve_many

EPOCH = "1700-01-01"


def _synthetic_batch(nt, n_series, rng):
    t = np.arange(nt) / 24.0
    cols = []
    for _ in range(n_series):
        phase = rng.uniform(0, 2 * np.pi)
        u = (
            np.cos(2 * np.pi * t / 12.42 + phase)
            + 0.35 * np.cos(2 * np.pi * t / 12.0)
            + 0.05 * rng.standard_normal(nt)
        )
        cols.append(u)
    return t, np.column_stack(cols)


def test_solve_many_infer_matches_solve_loop():
    rng = np.random.default_rng(2)
    t_full, _ = _synthetic_batch(24 * 31, 1, rng)
    u_full = _synthetic_batch(24 * 31, 1, rng)[1][:, 0]
    ref = solve(
        t_full,
        u_full,
        lat=21,
        constit=["M2", "S2", "K1", "O1"],
        conf_int="none",
        epoch=EPOCH,
        verbose=False,
    )
    idx = {n: i for i, n in enumerate(ref.name)}
    infer = make_infer_config(
        table=[
            (
                "S2",
                "M2",
                float(ref.A[idx["S2"]] / ref.A[idx["M2"]]),
                float(ref.g[idx["M2"]] - ref.g[idx["S2"]]),
            ),
        ],
    )
    nt = 24 * 14
    t, X = _synthetic_batch(nt, 4, rng)
    kw = {
        "lat": 21,
        "constit": "auto",
        "infer": infer,
        "conf_int": "none",
        "epoch": EPOCH,
        "verbose": False,
        "gpu": False,
    }
    om = solve_many(t, X, **kw)
    loop = [solve(t, X[:, s], **kw) for s in range(X.shape[1])]
    idx_many = {n: i for i, n in enumerate(om.name)}
    for s, one in enumerate(loop):
        for i, n in enumerate(one.name):
            j = idx_many[n]
            assert np.allclose(om.A[j, s], one.A[i], rtol=1e-8, atol=1e-10)
            assert np.allclose(om.g[j, s], one.g[i], rtol=1e-8, atol=1e-10)


def test_solve_many_infer_invalid_raises():
    t = np.arange(24 * 7) / 24.0
    X = np.cos(2 * np.pi * t / 12.42)[:, np.newaxis]
    with pytest.raises(ValueError, match="infer option"):
        solve_many(
            t,
            X,
            lat=10,
            infer={"reference_names": ("M2",)},
            epoch=EPOCH,
            verbose=False,
        )


def test_solve_many_gpu_infer_no_fallback():
    from utide._backend import gpu_available

    t = np.arange(24 * 14) / 24.0
    u = np.cos(2 * np.pi * t / 12.42)
    X = np.column_stack([u, u + 0.02])
    infer = make_infer_config(table=[("S2", "M2", 0.4, 10.0)])
    kw = {
        "lat": 45,
        "constit": ["M2", "K1", "O1"],
        "infer": infer,
        "conf_int": "none",
        "epoch": EPOCH,
        "verbose": False,
    }
    c_cpu = solve_many(t, X, gpu=False, **kw)
    if not gpu_available():
        pytest.skip("no GPU")
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        c_gpu = solve_many(t, X, gpu=True, **kw)
    fallback = [
        w
        for w in record
        if issubclass(w.category, UserWarning) and "CPU fallback" in str(w.message)
    ]
    assert not fallback
    idx = {n: i for i, n in enumerate(c_cpu.name)}
    for j, n in enumerate(c_gpu.name):
        i = idx[n]
        assert np.allclose(c_cpu.A[i], c_gpu.A[j], rtol=1e-9, atol=1e-11)
        assert np.allclose(c_cpu.g[i], c_gpu.g[j], rtol=1e-9, atol=1e-11)
