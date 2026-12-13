"""solve_many infer= with linear (and MC) confidence intervals."""

import numpy as np
import pytest

from utide import make_infer_config, solve, solve_many
from utide._backend import gpu_available
from utide.utilities import Bunch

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


def _infer_table_from_m2(nt, rng):
    t_full, u_full = (
        _synthetic_batch(nt, 1, rng)[0],
        _synthetic_batch(nt, 1, rng)[1][:, 0],
    )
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
    return make_infer_config(
        table=[
            (
                "S2",
                "M2",
                float(ref.A[idx["S2"]] / ref.A[idx["M2"]]),
                float(ref.g[idx["M2"]] - ref.g[idx["S2"]]),
            ),
        ],
    )


def test_solve_many_infer_linear_ci_present_and_matches_solve():
    rng = np.random.default_rng(11)
    infer = _infer_table_from_m2(24 * 31, rng)
    nt = 24 * 21
    t, X = _synthetic_batch(nt, 5, rng)
    kw = {
        "lat": 21,
        "constit": "auto",
        "infer": infer,
        "conf_int": "linear",
        "epoch": EPOCH,
        "verbose": False,
        "gpu": False,
    }
    om = solve_many(t, X, **kw)
    assert hasattr(om, "A_ci") and hasattr(om, "g_ci")
    assert om.A_ci.shape == om.A.shape
    assert np.all(np.isfinite(om.A_ci[:, 0]))

    names = list(om.name)
    assert "S2" in names
    assert np.isfinite(om.A_ci[names.index("S2"), 0])

    loop = [solve(t, X[:, s], **kw) for s in range(X.shape[1])]
    idx_many = {n: i for i, n in enumerate(om.name)}
    for s, one in enumerate(loop):
        for n in ("M2", "S2"):
            j, i = idx_many[n], list(one.name).index(n)
            np.testing.assert_allclose(om.A[j, s], one.A[i], rtol=1e-7, atol=1e-9)
            np.testing.assert_allclose(
                om.A_ci[j, s],
                one.A_ci[i],
                rtol=0.2,
                atol=1e-3,
            )


def test_solve_many_infer_mc_matches_solve():
    rng = np.random.default_rng(3)
    infer = _infer_table_from_m2(24 * 28, rng)
    t, X = _synthetic_batch(24 * 16, 2, rng)
    kw = {
        "lat": 21,
        "constit": ["M2", "S2", "K1", "O1"],
        "infer": infer,
        "conf_int": "MC",
        "MC_n": 40,
        "epoch": EPOCH,
        "verbose": False,
        "gpu": False,
    }
    om = solve_many(t, X, **kw)
    one = solve(t, X[:, 0], **kw)
    idx = {n: i for i, n in enumerate(om.name)}
    for n in ("M2", "S2"):
        np.testing.assert_allclose(
            om.A_ci[idx[n], 0],
            one.A_ci[list(one.name).index(n)],
            rtol=1.2,
        )


def _synthetic_uv(nt, n_series, rng):
    t = np.arange(nt) / 24.0
    u_cols, v_cols = [], []
    for _ in range(n_series):
        ph = rng.uniform(0, 2 * np.pi)
        u = (
            np.cos(2 * np.pi * t / 12.42 + ph)
            + 0.3 * np.cos(2 * np.pi * t / 12.0)
            + 0.05 * rng.standard_normal(nt)
        )
        v = (
            np.sin(2 * np.pi * t / 12.42 + ph)
            + 0.25 * np.sin(2 * np.pi * t / 12.0)
            + 0.05 * rng.standard_normal(nt)
        )
        u_cols.append(u)
        v_cols.append(v)
    return t, np.column_stack(u_cols), np.column_stack(v_cols)


def test_solve_many_infer_mc_2d_finite_and_matches_solve():
    rng = np.random.default_rng(17)
    nt = 24 * 14
    t, U, V = _synthetic_uv(nt, 2, rng)
    infer = Bunch(
        inferred_names=("S2",),
        reference_names=("M2",),
        amp_ratios=(0.4, 0.35),
        phase_offsets=(5.0, 4.0),
        approximate=False,
    )
    kw = {
        "lat": 10,
        "constit": ["M2", "S2", "K1", "O1"],
        "infer": infer,
        "conf_int": "MC",
        "MC_n": 35,
        "epoch": EPOCH,
        "verbose": False,
        "gpu": False,
    }
    om = solve_many(t, U, V, **kw)
    for key in ("Lsmaj_ci", "Lsmin_ci", "theta_ci", "g_ci"):
        assert hasattr(om, key)
        assert om[key].shape[0] == len(om.name)
    names = list(om.name)
    assert "S2" in names
    j = names.index("S2")
    assert np.all(np.isfinite(om.Lsmaj_ci[j]))
    assert np.all(np.isfinite(om.g_ci[j]))

    one = solve(t, U[:, 0], V[:, 0], **kw)
    i = list(one.name).index("S2")
    np.testing.assert_allclose(om.Lsmaj_ci[j, 0], one.Lsmaj_ci[i], rtol=1.2)
    np.testing.assert_allclose(om.g_ci[j, 0], one.g_ci[i], rtol=1.2)


@pytest.mark.skipif(not gpu_available(), reason="CuPy/CUDA not available")
def test_solve_many_infer_linear_ci_gpu_matches_cpu():
    rng = np.random.default_rng(11)
    infer = _infer_table_from_m2(24 * 31, rng)
    t, X = _synthetic_batch(24 * 21, 3, rng)
    kw = {
        "lat": 21,
        "constit": "auto",
        "infer": infer,
        "conf_int": "linear",
        "epoch": EPOCH,
        "verbose": False,
    }
    cpu = solve_many(t, X, gpu=False, **kw)
    gpu = solve_many(t, X, gpu=True, **kw)
    order = [list(gpu.name).index(n) for n in cpu.name]
    np.testing.assert_allclose(cpu.A_ci, gpu.A_ci[order], rtol=1e-5, atol=1e-8)
    np.testing.assert_allclose(cpu.g_ci, gpu.g_ci[order], rtol=1e-5, atol=1e-6)

    t, U, V = _synthetic_uv(24 * 16, 2, rng)
    infer2 = Bunch(
        inferred_names=("S2",),
        reference_names=("M2",),
        amp_ratios=(0.4, 0.35),
        phase_offsets=(5.0, 4.0),
        approximate=False,
    )
    kw2 = {
        "lat": 10,
        "constit": ["M2", "S2", "K1", "O1"],
        "infer": infer2,
        "conf_int": "linear",
        "epoch": EPOCH,
        "verbose": False,
    }
    cpu2 = solve_many(t, U, V, gpu=False, **kw2)
    gpu2 = solve_many(t, U, V, gpu=True, **kw2)
    order = [list(gpu2.name).index(n) for n in cpu2.name]
    np.testing.assert_allclose(
        cpu2.Lsmaj_ci,
        gpu2.Lsmaj_ci[order],
        rtol=1e-5,
        atol=1e-8,
        equal_nan=True,
    )
    np.testing.assert_allclose(
        cpu2.g_ci,
        gpu2.g_ci[order],
        rtol=1e-5,
        atol=1e-6,
        equal_nan=True,
    )
    assert np.array_equal(np.isfinite(cpu2.Lsmaj_ci), np.isfinite(gpu2.Lsmaj_ci[order]))
