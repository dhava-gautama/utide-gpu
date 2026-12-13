"""Public astronomy / vuf / predict_constants API."""

import numpy as np

from utide import astron, predict_constants, reconstruct, solve, vuf
from utide.astronomy import ut_astron

EPOCH = "2000-01-01"
CONSTIT = ["M2", "S2", "K1"]


def _series(nt=24 * 14):
    t = np.arange(nt) / 24.0
    u = np.cos(2 * np.pi * t / (12.42 / 24)) + 0.05 * np.random.randn(nt)
    return t, u


def test_astron_matches_ut_astron():
    jd = np.array([730120.5, 730485.25])
    a1, ad1 = astron(jd)
    a2, ad2 = ut_astron(jd)
    np.testing.assert_allclose(a1, a2)
    np.testing.assert_allclose(ad1, ad2)


def test_vuf_finite_for_constituents():
    t = np.linspace(730100.0, 730120.0, 48)
    out = vuf(t, CONSTIT, lat=45.0, tref=float(np.mean(t)))
    assert out.u.shape == (len(t), len(CONSTIT))
    assert np.all(np.isfinite(out.u))
    assert np.all(np.isfinite(out.v))
    assert np.all(np.isfinite(out.f))
    assert list(out.name) == CONSTIT


def test_predict_constants_matches_reconstruct():
    t, u = _series()
    coef = solve(
        t,
        u,
        lat=30.0,
        constit=CONSTIT,
        epoch=EPOCH,
        conf_int="none",
        verbose=False,
    )
    tr = reconstruct(t, coef, epoch=EPOCH, verbose=False, min_SNR=0, min_PE=0)
    pc = predict_constants(t, coef, epoch=EPOCH, verbose=False)
    np.testing.assert_allclose(pc.h, tr.h, rtol=1e-10, atol=1e-10)

    minimal = {
        "name": list(coef.name),
        "A": np.asarray(coef.A),
        "g": np.asarray(coef.g),
        "mean": float(coef.mean),
        "slope": float(coef.slope),
    }
    pc2 = predict_constants(
        t,
        minimal,
        lat=30.0,
        epoch=EPOCH,
        tref=float(coef.aux.reftime),
        trend=True,
        verbose=False,
    )
    np.testing.assert_allclose(pc2.h, tr.h, rtol=1e-9, atol=1e-9)
