"""Tests for additive shallow= constituent option."""

import numpy as np
import pytest

from utide import solve, solve_many

EPOCH = "2000-01-01"


def _long_series(nt=2 * 365 * 24):
    t = np.arange(nt) / 24.0
    u = np.cos(2 * np.pi * t / 12.42) + 0.05 * np.cos(2 * np.pi * 4 * t / 12.42)
    return t, u


def test_auto_shallow_appends_m4():
    # One day auto picks only M2; shallow=("M4",) appends M4.
    nt = 24
    t = np.arange(nt) / 24.0
    u = np.cos(2 * np.pi * t / 12.42)
    base = solve(
        t,
        u,
        lat=45,
        constit="auto",
        conf_int="none",
        epoch=EPOCH,
        verbose=False,
    )
    with_shallow = solve(
        t,
        u,
        lat=45,
        constit="auto",
        shallow=("M4",),
        conf_int="none",
        epoch=EPOCH,
        verbose=False,
    )
    assert "M4" not in list(base.name)
    assert "M4" in list(with_shallow.name)


def test_explicit_constit_shallow_appends():
    t, u = _long_series(nt=365 * 24)
    constit = ["M2", "S2", "K1", "O1"]
    coef = solve(
        t,
        u,
        lat=30,
        constit=constit,
        shallow=("M4",),
        conf_int="none",
        epoch=EPOCH,
        verbose=False,
    )
    names = list(coef.name)
    assert set(constit) <= set(names)
    assert "M4" in names


def test_shallow_dedupes():
    t, u = _long_series(nt=365 * 24)
    coef = solve(
        t,
        u,
        lat=30,
        constit=["M2", "M4"],
        shallow=("M4", "MS4"),
        conf_int="none",
        epoch=EPOCH,
        verbose=False,
    )
    names = list(coef.name)
    assert names.count("M4") == 1
    assert "MS4" in names


def test_shallow_bad_name():
    t, u = _long_series(nt=24 * 31)
    with pytest.raises(ValueError, match="unknown constituent"):
        solve(
            t,
            u,
            lat=0,
            constit=["M2"],
            shallow=("NOT_A_TIDE",),
            conf_int="none",
            epoch=EPOCH,
            verbose=False,
        )


def test_solve_many_shallow_includes_m4():
    t, u = _long_series(nt=365 * 24)
    om = solve_many(
        t,
        u,
        lat=40,
        constit=["M2", "S2"],
        shallow=("M4",),
        gpu=False,
        epoch=EPOCH,
        verbose=False,
    )
    assert "M4" in list(om.name)
