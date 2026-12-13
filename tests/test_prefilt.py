"""MATLAB UTide PreFilt: public solve / solve_many option scales ut_E."""

import numpy as np
import pytest

pytest.importorskip("hypothesis")
from hypothesis import given, settings
from hypothesis import strategies as st

from utide import solve, solve_many
from utide._opts import validate_prefilt
from utide.harmonics import ut_E

EPOCH = "2000-01-01"
t = np.arange(24 * 30) / 24.0
# Synthetic M2 + S2
u = 1.5 * np.cos(2 * np.pi * t / 0.517525) + 0.4 * np.cos(2 * np.pi * t / 0.5)


def _flat_prefilt(P=2.0):
    # Flat transfer over a wide band covering all tides (cph).
    return {
        "P": np.array([P, P], dtype=float),
        "frq": np.array([0.0, 1.0], dtype=float),
        "rng": np.array([0.01, 100.0], dtype=float),
    }


def test_validate_prefilt_none_and_empty():
    assert validate_prefilt(None) is None
    assert validate_prefilt([]) is None
    assert validate_prefilt(()) is None
    assert validate_prefilt({}) is None


def test_validate_prefilt_requires_keys():
    with pytest.raises(ValueError, match="prefilt must include keys"):
        validate_prefilt({"P": [1.0], "frq": [0.0]})
    with pytest.raises(ValueError, match="mapping with keys"):
        validate_prefilt([1.0, 2.0])
    with pytest.raises(ValueError, match="equal length"):
        validate_prefilt({"P": [1.0], "frq": [0.0, 1.0], "rng": [0.01, 100]})


def test_ut_E_prefilt_scales_columns():
    # Minimal call: nodal/raw off so basis is pure exp; P=2 doubles E.
    frq = np.array([1.0 / 12.42, 1.0 / 12.0])  # approx M2/S2 cph
    lind = np.array([0, 1])
    ng = [0, 1, 0, 1]  # nodsatnone + gwchnone → fast path
    E0 = ut_E(t[:48], t[:48].mean(), frq, lind, 45.0, ng, None)
    E2 = ut_E(t[:48], t[:48].mean(), frq, lind, 45.0, ng, _flat_prefilt(2.0))
    np.testing.assert_allclose(E2, 2.0 * E0, rtol=1e-12)


def test_solve_prefilt_halves_amplitudes():
    kw = {
        "lat": 45.0,
        "constit": ["M2", "S2"],
        "conf_int": "none",
        "epoch": EPOCH,
        "verbose": False,
        "trend": False,
    }
    c0 = solve(t, u, **kw)
    c1 = solve(t, u, prefilt=_flat_prefilt(2.0), **kw)
    by0 = dict(zip(c0.name, c0.A, strict=False))
    by1 = dict(zip(c1.name, c1.A, strict=False))
    for name in ("M2", "S2"):
        assert by1[name] == pytest.approx(by0[name] / 2.0, rel=1e-6)


def test_solve_many_prefilt_matches_solve():
    kw = {
        "lat": 45.0,
        "constit": ["M2", "S2"],
        "conf_int": "none",
        "epoch": EPOCH,
        "verbose": False,
        "trend": False,
        "gpu": False,
    }
    pf = _flat_prefilt(2.0)
    c = solve(t, u, prefilt=pf, **{k: v for k, v in kw.items() if k != "gpu"})
    cm = solve_many(t, u[:, None], prefilt=pf, **kw)
    by = dict(zip(c.name, c.A, strict=False))
    for i, name in enumerate(cm.name):
        assert cm.A[i, 0] == pytest.approx(by[name], rel=1e-6, abs=1e-8)


def test_solve_invalid_prefilt_raises():
    with pytest.raises(ValueError, match="prefilt"):
        solve(
            t,
            u,
            lat=45.0,
            constit=["M2"],
            conf_int="none",
            epoch=EPOCH,
            verbose=False,
            prefilt={"P": [1.0]},
        )


@given(scale=st.floats(min_value=1.5, max_value=4.0))
@settings(max_examples=15, deadline=None)
def test_solve_prefilt_one_constit_scales_A(scale):
    """P>1 enlarges the basis column → fitted A shrinks (~1/P) and stays finite ≥0."""
    kw = {
        "lat": 45.0,
        "constit": ["M2"],
        "conf_int": "none",
        "epoch": EPOCH,
        "verbose": False,
        "trend": False,
    }
    c0 = solve(t, u, **kw)
    c1 = solve(t, u, prefilt=_flat_prefilt(scale), **kw)
    a0 = float(dict(zip(c0.name, c0.A, strict=False))["M2"])
    a1 = float(dict(zip(c1.name, c1.A, strict=False))["M2"])
    assert np.isfinite(a1) and a1 >= 0.0
    assert a1 < a0 or np.isclose(a1, a0 / scale, rtol=1e-5)
