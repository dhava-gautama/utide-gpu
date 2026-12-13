"""solve_many Monte Carlo confidence intervals."""

import numpy as np
import pytest
from test_solve_many import CONSTIT, EPOCH, _series

from utide import solve, solve_many
from utide._opts import validate_mc_n


def _assert_finite_mc(om):
    assert hasattr(om, "A_ci") and hasattr(om, "g_ci")
    assert np.all(np.isfinite(om.A_ci))
    assert np.all(np.isfinite(om.g_ci))
    assert np.all(om.A_ci >= 0)
    assert np.all(om.g_ci >= 0)


@pytest.mark.parametrize("mc_n", [20, 40])
def test_solve_many_mc_finite_and_matches_solve(mc_n):
    np.random.seed(123)
    t, u = _series()
    X = np.column_stack([u, 0.85 * u + 0.02 * np.random.randn(len(u))])
    kw = {
        "lat": 45,
        "constit": CONSTIT,
        "gpu": False,
        "epoch": EPOCH,
        "verbose": False,
        "trend": True,
        "conf_int": "MC",
        "MC_n": mc_n,
    }
    om = solve_many(t, X, **kw)
    _assert_finite_mc(om)

    for s in range(X.shape[1]):
        np.random.seed(123)
        c = solve(
            t,
            X[:, s],
            method="ols",
            conf_int="MC",
            MC_n=mc_n,
            lat=45,
            constit=CONSTIT,
            epoch=EPOCH,
            verbose=False,
            trend=True,
        )
        order = [list(om.name).index(n) for n in c.name]
        np.testing.assert_allclose(om.A[order, s], c.A, rtol=1e-8, atol=1e-10)
        # Monte Carlo noise: same seed sequence advances per series in batch.
        assert np.median(om.A_ci[order, s] / c.A_ci) > 0.25
        assert np.median(om.A_ci[order, s] / c.A_ci) < 4.0


def test_solve_many_mc_n_wiring():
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
        conf_int="MC",
        MC_n=30,
    )
    _assert_finite_mc(om)
    with pytest.raises(ValueError, match="positive integer"):
        solve_many(
            t,
            X,
            lat=45,
            constit=CONSTIT,
            gpu=False,
            epoch=EPOCH,
            verbose=False,
            conf_int="MC",
            MC_n=0,
        )
    validate_mc_n(30)


def test_solve_many_gappy_ne_linear_ci_finite():
    t, u = _series()
    X = u.copy()
    X[50:80] = np.nan
    X2 = X[:, np.newaxis]
    om = solve_many(
        t,
        X2,
        lat=45,
        constit=CONSTIT,
        gpu=False,
        epoch=EPOCH,
        verbose=False,
        gappy="ne",
        conf_int="linear",
    )
    assert hasattr(om, "A_ci")
    assert np.all(np.isfinite(om.A_ci[:, 0]))
    c = solve(
        t,
        X,
        method="ols",
        conf_int="linear",
        lat=45,
        constit=CONSTIT,
        epoch=EPOCH,
        verbose=False,
    )
    order = [list(om.name).index(n) for n in c.name]
    np.testing.assert_allclose(om.A_ci[order, 0], c.A_ci, rtol=0.05, atol=1e-3)


def test_solve_many_infer_linear_ci_finite():
    t, u = _series()
    from utide import make_infer_config

    infer = make_infer_config(table=[("S2", "M2", 0.5, 0.0)])
    X = u[:, np.newaxis]
    om = solve_many(
        t,
        X,
        lat=45,
        constit=CONSTIT,
        infer=infer,
        gpu=False,
        epoch=EPOCH,
        verbose=False,
        conf_int="linear",
    )
    assert np.all(np.isfinite(om.A_ci))
