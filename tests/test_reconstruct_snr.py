"""Prediction-time SNR/PE filtering parity (reconstruct vs subset coef)."""

import numpy as np
import pytest

from utide import reconstruct, reconstruct_many, solve, solve_many
from utide.utilities import Bunch

EPOCH = "2000-01-01"
CONSTIT = ["M2", "S2", "K1", "O1"]


def _series(nt=24 * 30, seed=3):
    rng = np.random.default_rng(seed)
    t = np.arange(nt) / 24.0
    u = (
        np.cos(2 * np.pi * t / (12.42 / 24))
        + 0.35 * np.cos(2 * np.pi * t / (12.0 / 24))
        + 0.25 * np.cos(2 * np.pi * t / (23.93 / 24))
        + 0.1 * rng.standard_normal(nt)
    )
    return t, u


def _subset_coef_scalar(coef, min_SNR, min_PE):
    """Coef with only constituents that pass reconstruct's SNR/PE gates."""
    twodim = coef.aux.opt.twodim
    names = np.asarray(coef.name)
    n = len(names)
    if (min_SNR == 0 and min_PE == 0) or coef.aux.opt.nodiagn:
        return coef
    if twodim:
        E = coef.Lsmaj**2 + coef.Lsmin**2
        N = (coef.Lsmaj_ci / 1.96) ** 2 + (coef.Lsmin_ci / 1.96) ** 2
    else:
        E = coef.A**2
        N = (coef.A_ci / 1.96) ** 2
    SNR = E / N
    PE = 100 * E / E.sum()
    with np.errstate(invalid="ignore"):
        keep = np.logical_and(SNR >= min_SNR, PE >= min_PE)

    out = Bunch(aux=coef.aux)
    for key, val in coef.items():
        if key == "aux":
            continue
        if isinstance(val, np.ndarray) and val.shape[0] == n:
            out[key] = val[keep]
        elif key == "name":
            out.name = names[keep]
        else:
            out[key] = val
    if hasattr(coef.aux, "frq"):
        out.aux = Bunch(coef.aux)
        out.aux.frq = np.asarray(coef.aux.frq)[keep]
        out.aux.lind = np.asarray(coef.aux.lind)[keep]
    return out


@pytest.mark.parametrize("min_SNR", [0.0, 2.0, 5.0])
@pytest.mark.parametrize("min_PE", [0.0, 5.0])
def test_reconstruct_min_snr_matches_subset_coef(min_SNR, min_PE):
    t, u = _series()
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
    sub = _subset_coef_scalar(coef, min_SNR, min_PE)
    a = reconstruct(t, coef, epoch=EPOCH, min_SNR=min_SNR, min_PE=min_PE, verbose=False)
    b = reconstruct(t, sub, epoch=EPOCH, min_SNR=0, min_PE=0, verbose=False)
    np.testing.assert_allclose(a.h, b.h, rtol=1e-9, atol=1e-8)


def test_reconstruct_many_min_snr_matches_per_series_reconstruct():
    t, u = _series()
    X = np.column_stack([u, 0.85 * u + 0.02, 1.15 * u - 0.03])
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
    min_SNR, min_PE = 2.0, 0.0
    H = reconstruct_many(t, om, epoch=EPOCH, gpu=False, min_SNR=min_SNR, min_PE=min_PE)
    assert H.shape == (len(t), 3)
    for s in range(3):
        c = solve(
            t,
            X[:, s],
            lat=45,
            constit=CONSTIT,
            method="ols",
            conf_int="linear",
            epoch=EPOCH,
            verbose=False,
        )
        sub = _subset_coef_scalar(c, min_SNR, min_PE)
        h_ref = reconstruct(t, sub, epoch=EPOCH, min_SNR=0, min_PE=0, verbose=False).h
        np.testing.assert_allclose(H[:, s], h_ref, rtol=1e-8, atol=1e-7)


@pytest.mark.parametrize("min_SNR", [0.0, 2.0])
@pytest.mark.parametrize("min_PE", [0.0, 5.0])
def test_reconstruct_many_gpu_cpu_snr_parity(min_SNR, min_PE):
    cupy = pytest.importorskip("cupy", reason="CuPy not installed")
    from utide._backend import gpu_available

    if not gpu_available():
        pytest.skip("CUDA GPU not available")

    t, u = _series(nt=24 * 14)
    X = np.column_stack([u, 0.9 * u])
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
    Hc = reconstruct_many(t, om, epoch=EPOCH, gpu=False, min_SNR=min_SNR, min_PE=min_PE)
    Hg = reconstruct_many(t, om, epoch=EPOCH, gpu=True, min_SNR=min_SNR, min_PE=min_PE)
    del cupy
    np.testing.assert_allclose(Hc, Hg, rtol=1e-4, atol=1e-5)


def test_reconstruct_many_gpu_cpu_constit_parity():
    cupy = pytest.importorskip("cupy", reason="CuPy not installed")
    from utide._backend import gpu_available

    if not gpu_available():
        pytest.skip("CUDA GPU not available")

    t, u = _series(nt=24 * 14)
    X = np.column_stack([u, 0.9 * u])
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
    Hc = reconstruct_many(
        t,
        om,
        epoch=EPOCH,
        gpu=False,
        constit=["M2"],
        min_SNR=0,
        min_PE=0,
    )
    Hg = reconstruct_many(
        t,
        om,
        epoch=EPOCH,
        gpu=True,
        constit=["M2"],
        min_SNR=0,
        min_PE=0,
    )
    del cupy
    np.testing.assert_allclose(Hc, Hg, rtol=1e-4, atol=1e-5)


def test_reconstruct_constit_subset_matches_min_snr0():
    t, u = _series()
    coef = solve(
        t,
        u,
        lat=45,
        constit=CONSTIT,
        method="ols",
        conf_int="none",
        epoch=EPOCH,
        verbose=False,
    )
    h_m2 = reconstruct(
        t,
        coef,
        epoch=EPOCH,
        constit=["M2"],
        min_SNR=0,
        min_PE=0,
        verbose=False,
    )
    names = list(coef.name)
    keep = np.array([n == "M2" for n in names])
    sub = Bunch(aux=coef.aux)
    n = len(names)
    for key, val in coef.items():
        if key == "aux":
            continue
        if isinstance(val, np.ndarray) and val.shape[0] == n:
            sub[key] = val[keep]
        elif key == "name":
            sub.name = np.asarray(names)[keep]
        else:
            sub[key] = val
    sub.aux = Bunch(coef.aux)
    sub.aux.frq = np.asarray(coef.aux.frq)[keep]
    sub.aux.lind = np.asarray(coef.aux.lind)[keep]
    h_ref = reconstruct(t, sub, epoch=EPOCH, min_SNR=0, min_PE=0, verbose=False)
    np.testing.assert_allclose(h_m2.h, h_ref.h, rtol=1e-9, atol=1e-8)

    X = np.column_stack([u, 0.9 * u])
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
    H = reconstruct_many(
        t,
        om,
        epoch=EPOCH,
        gpu=False,
        constit=["M2"],
        min_SNR=0,
        min_PE=0,
    )
    for s in range(2):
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
        h_s = reconstruct(
            t,
            c,
            epoch=EPOCH,
            constit=["M2"],
            min_SNR=0,
            min_PE=0,
            verbose=False,
        )
        np.testing.assert_allclose(H[:, s], h_s.h, rtol=1e-8, atol=1e-7)
