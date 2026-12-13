"""MATLAB UTide diagnostic/metadata parity smoke tests."""

import numpy as np

from utide import date2num, normalize_time, num2date, solve, solve_many, summary

EPOCH = "2000-01-01"
CONSTIT = ["M2", "S2", "K1"]


def _t_u(nt=24 * 14):
    t = np.arange(nt) / 24.0
    u = np.cos(2 * np.pi * t / (12.42 / 24)) + 0.05 * np.random.randn(nt)
    return t, u


def test_rundescr_after_solve():
    t, u = _t_u()
    coef = solve(
        t,
        u,
        lat=30.0,
        constit=CONSTIT,
        epoch=EPOCH,
        conf_int="none",
        verbose=False,
    )
    rd = coef.aux.rundescr
    assert isinstance(rd, str)
    assert rd.strip()
    assert "nNR=" in rd
    assert "method=" in rd
    assert "latitude=30" in rd


def test_summary_contains_constituent_names():
    t, u = _t_u()
    coef = solve(
        t,
        u,
        lat=30.0,
        constit=CONSTIT,
        epoch=EPOCH,
        conf_int="linear",
        verbose=False,
    )
    text = summary(coef, print=False)
    assert isinstance(text, str) and text.strip()
    for name in CONSTIT:
        assert name in text


def test_date2num_roundtrip_and_epochs():
    dn = date2num("2000-06-15", epoch=EPOCH)
    back = num2date(dn, epoch=EPOCH)
    assert np.datetime_as_string(back, unit="D") == "2000-06-15"

    py = normalize_time(np.array([693595.1]), epoch="python")
    mat = normalize_time(np.array([693961.1]), epoch="matlab")
    np.testing.assert_allclose(py, mat, rtol=0, atol=1e-6)


def test_solve_many_rundescr():
    t, u = _t_u()
    X = np.column_stack([u, 0.9 * u])
    om = solve_many(
        t,
        X,
        lat=40.0,
        constit=CONSTIT,
        epoch=EPOCH,
        gpu=False,
        verbose=False,
    )
    assert hasattr(om.aux, "rundescr")
    assert "solve_many" in om.aux.rundescr
    assert "series=2" in om.aux.rundescr
