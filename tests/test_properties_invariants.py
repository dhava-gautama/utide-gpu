"""
Hypothesis property tests for core UTide solve/reconstruct invariants (CPU).

Covered:
  - Physical bounds on A, g, and 2-D ellipse fields after solve.
  - PE in [0, 100] when diagnostics are enabled (conf_int != none).
  - Inference coupling for tabular infer configs on clean synthetics.
  - reconstruct min_SNR/min_PE vs manual coef subsetting.
  - solve vs one-column solve_many coefficient agreement.
  - Time/epoche representation invariance via normalize_time rules.

Post-smoke (this file, Hypothesis):
  - solve vs solve_many A/g matched by constituent name (OLS and tiny robust).
  - reconstruct min_SNR/min_PE: kept rows have SNR/PE at/above threshold when CI exists.
  - reconstruct_many min_SNR/min_PE keep masks per series when A_ci is present.
  - solve vs solve_many A/g by name with infer= (1-D).
  - order_constit='frequency' sorts by frequency (solve and solve_many).
  - 2-D UV solve vs solve_many Lsmaj by name (S=1 column).
  - solve_many gappy='ne' amplitudes match dropped-row OLS (solve).
  - order_constit='PE' is monotonically decreasing PE when diagnostics exist.
  - MC_n sets nrlzn and finite A_ci for conf_int='MC'.
  - summary() and to_text() are non-empty and include a constituent name.
  - infer coupling A_i ≈ r * A_ref via ``infer_coupling_amplitude_phase``.
  - gpu=True without CuPy raises RuntimeError (skipped if CuPy is importable).
  - white=True + conf_int='linear': finite A_ci; solve_many matches solve by name.
  - nodal/phase 'linear_time': finite A >= 0; loose parity vs default nodal by name.

Open / deferred:
  - Formal proofs of bounds under all option combinations (nodal, band, gappy).
  - GPU batched paths and inference inside solve_many.
  - SNR positivity when CIs are degenerate (invalid values may occur).
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("hypothesis")
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from utide import (
    make_infer_config,
    normalize_time,
    reconstruct,
    reconstruct_many,
    solve,
    solve_many,
    summary,
    to_text,
)
from utide._invariants import infer_coupling_amplitude_phase
from utide._ut_constants import ut_constants
from utide.diagnostics import _PE, _SNR
from utide.utilities import Bunch

_FREQ_CPD = 24 * np.asarray(ut_constants.const.freq)
_NAME_TO_IDX = {str(n): i for i, n in enumerate(ut_constants.const.name)}

EPOCH = "2000-01-01"
_SMALL_CONSTIT = ("M2", "S2", "K1")
_CONSTIT_SET = st.sampled_from(
    [
        ("M2",),
        ("M2", "S2"),
        ("M2", "K1"),
        ("M2", "S2", "K1"),
    ],
)
_MIN_SNR_SET = st.sampled_from([0.0, 1.0, 2.0, 5.0])
_MIN_PE_SET = st.sampled_from([0.0, 1.0, 5.0, 10.0])
_FREQ_ORDER_CONSTIT = ("S2", "M2", "O1", "K1")


def _cupy_importable() -> bool:
    try:
        import cupy  # noqa: F401
    except ImportError:
        return False
    return True


def _A_g_by_name(coef, series=None):
    names = [str(n) for n in np.asarray(coef.name)]
    A = np.asarray(coef.A)
    g = np.asarray(coef.g)
    if series is not None:
        A = A[:, series]
        g = g[:, series]
    return {n: (float(A[i]), float(g[i])) for i, n in enumerate(names)}


def _Lsmaj_by_name(coef, series=None):
    names = [str(n) for n in np.asarray(coef.name)]
    Lsmaj = np.asarray(coef.Lsmaj)
    if series is not None:
        Lsmaj = Lsmaj[:, series]
    return {n: float(Lsmaj[i]) for i, n in enumerate(names)}


def _hourly_t(ndays: int, t0_days: float = 735604.0) -> np.ndarray:
    nt = ndays * 24
    return np.linspace(t0_days, t0_days + ndays, nt)


def _synthetic_scalar(
    t: np.ndarray,
    constituents: tuple[str, ...],
    amps: dict[str, float],
    phases_deg: dict[str, float],
    noise_scale: float,
    rng: np.random.Generator,
) -> np.ndarray:
    tref = 0.5 * (t[0] + t[-1])
    u = np.zeros_like(t, dtype=float)
    for name in constituents:
        j = _NAME_TO_IDX[name]
        phase = np.deg2rad(phases_deg[name])
        arg = 2 * np.pi * (t - tref) * _FREQ_CPD[j] - phase
        u += amps[name] * np.cos(arg)
    if noise_scale > 0:
        u += noise_scale * rng.standard_normal(t.size)
    return u


def _synthetic_uv(
    t: np.ndarray,
    name: str,
    amp: float,
    phase_deg: float,
    noise_scale: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    j = _NAME_TO_IDX[name]
    tref = 0.5 * (t[0] + t[-1])
    phase = np.deg2rad(phase_deg)
    arg = 2 * np.pi * (t - tref) * _FREQ_CPD[j] - phase
    u = amp * np.cos(arg)
    v = amp * np.sin(arg)
    if noise_scale > 0:
        u += noise_scale * rng.standard_normal(t.size)
        v += noise_scale * rng.standard_normal(t.size)
    return u, v


def _assert_scalar_physical_bounds(coef) -> None:
    assert np.all(np.isfinite(coef.A))
    assert np.all(coef.A >= 0)
    assert np.all(np.isfinite(coef.g))
    assert np.all(coef.g >= 0)
    assert np.all(coef.g < 360)


def _assert_twodim_physical_bounds(coef) -> None:
    assert np.all(np.isfinite(coef.g))
    assert np.all(coef.g >= 0)
    assert np.all(coef.g < 360)
    assert np.all(np.isfinite(coef.Lsmaj))
    assert np.all(np.isfinite(coef.Lsmin))
    assert np.all(np.isfinite(coef.theta))
    assert np.all(coef.Lsmaj >= np.abs(coef.Lsmin))
    assert np.all(coef.theta >= 0)
    assert np.all(coef.theta < 180)


def _subset_coef_scalar(coef, min_SNR: float, min_PE: float):
    """Mirror reconstruct SNR/PE gating (scalar diagnostics)."""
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


def _phase_close(a: float, b: float, atol: float = 2.0) -> bool:
    d = (a - b) % 360
    d = min(d, 360 - d)
    return d <= atol


_SOLVE_BASE = {
    "lat": 42.0,
    "method": "ols",
    "phase": "raw",
    "nodal": False,
    "trend": False,
    "verbose": False,
    "epoch": "python",
}


def _solve_kw(**overrides):
    return {**_SOLVE_BASE, "conf_int": "none", **overrides}


@given(
    ndays=st.integers(min_value=5, max_value=14),
    constits=_CONSTIT_SET,
    noise=st.floats(min_value=0.0, max_value=0.08),
)
@settings(max_examples=20, deadline=None)
def test_solve_scalar_physical_bounds(ndays, constits, noise):
    rng = np.random.default_rng(0)
    t = _hourly_t(ndays)
    amps = {n: rng.uniform(0.1, 1.5) for n in constits}
    phases = {n: rng.uniform(0.0, 359.0) for n in constits}
    u = _synthetic_scalar(t, constits, amps, phases, noise, rng)
    coef = solve(t, u, constit=list(constits), **_solve_kw())
    _assert_scalar_physical_bounds(coef)


@given(
    ndays=st.integers(min_value=7, max_value=14),
    amp=st.floats(min_value=0.2, max_value=1.2),
    phase_deg=st.floats(min_value=0.0, max_value=359.0),
    noise=st.floats(min_value=0.0, max_value=0.05),
)
@settings(max_examples=15, deadline=None)
def test_solve_twodim_physical_bounds(ndays, amp, phase_deg, noise):
    rng = np.random.default_rng(1)
    t = _hourly_t(ndays)
    u, v = _synthetic_uv(t, "M2", amp, phase_deg, noise, rng)
    coef = solve(t, u, v, constit=["M2", "S2"], **_solve_kw())
    _assert_twodim_physical_bounds(coef)


@given(
    ndays=st.integers(min_value=10, max_value=21),
    noise=st.floats(min_value=0.0, max_value=0.06),
)
@settings(max_examples=15, deadline=None)
def test_solve_pe_bounds_when_diagnostics(ndays, noise):
    rng = np.random.default_rng(2)
    constits = ("M2", "S2", "K1")
    t = _hourly_t(ndays)
    amps = {n: rng.uniform(0.2, 1.0) for n in constits}
    phases = {n: rng.uniform(0.0, 359.0) for n in constits}
    u = _synthetic_scalar(t, constits, amps, phases, noise, rng)
    coef = solve(t, u, constit=list(constits), **_solve_kw(conf_int="linear"))
    assume(not coef.aux.opt.nodiagn)
    PE = np.asarray(coef.PE if "PE" in coef else _PE(coef), dtype=float)
    assert np.all(np.isfinite(PE))
    assert np.all(PE >= 0)
    assert np.all(PE <= 100 + 1e-6)
    np.testing.assert_allclose(PE.sum(), 100.0, rtol=0, atol=1e-5)


@given(
    ratio=st.floats(min_value=0.15, max_value=0.55),
    phase_lag=st.floats(min_value=5.0, max_value=40.0),
    noise=st.floats(min_value=0.0, max_value=0.03),
)
@settings(max_examples=12, deadline=None)
def test_infer_coupling_s2_from_m2(ratio, phase_lag, noise):
    """Inferred constituent tracks reference via tabular infer ratios."""
    rng = np.random.default_rng(3)
    ndays = 21
    t = _hourly_t(ndays)
    m2_amp, m2_phase = 1.0, 30.0
    s2_phase = (m2_phase - phase_lag) % 360
    u = _synthetic_scalar(
        t,
        ("M2", "S2"),
        {"M2": m2_amp, "S2": ratio * m2_amp},
        {"M2": m2_phase, "S2": s2_phase},
        noise,
        rng,
    )
    infer = make_infer_config(
        table=[("S2", "M2", ratio, phase_lag)],
        approximate=False,
    )
    short = slice(0, 24 * 10)
    coef = solve(
        t[short],
        u[short],
        constit=["M2", "S2"],
        infer=infer,
        **_solve_kw(),
    )
    idx = {n: i for i, n in enumerate(coef.name)}
    assume("M2" in idx and "S2" in idx)
    a_m2, a_s2 = coef.A[idx["M2"]], coef.A[idx["S2"]]
    g_m2, g_s2 = coef.g[idx["M2"]], coef.g[idx["S2"]]
    if a_m2 < 0.05:
        return
    np.testing.assert_allclose(a_s2 / a_m2, ratio, rtol=0.25, atol=0.12)
    assert _phase_close(g_s2, g_m2 - phase_lag, atol=8.0)


@given(min_SNR=_MIN_SNR_SET)
@settings(max_examples=8, deadline=None)
def test_reconstruct_min_snr_subset_hypothesis(min_SNR):
    rng = np.random.default_rng(4)
    nt = 24 * 14
    t = np.arange(nt) / 24.0
    u = (
        np.cos(2 * np.pi * t / (12.42 / 24))
        + 0.35 * np.cos(2 * np.pi * t / (12.0 / 24))
        + 0.1 * rng.standard_normal(nt)
    )
    coef = solve(
        t,
        u,
        lat=45,
        constit=["M2", "S2", "K1", "O1"],
        method="ols",
        conf_int="linear",
        epoch=EPOCH,
        verbose=False,
    )
    sub = _subset_coef_scalar(coef, min_SNR, 0.0)
    a = reconstruct(t, coef, epoch=EPOCH, min_SNR=min_SNR, min_PE=0, verbose=False)
    b = reconstruct(t, sub, epoch=EPOCH, min_SNR=0, min_PE=0, verbose=False)
    np.testing.assert_allclose(a.h, b.h, rtol=1e-9, atol=1e-8)


@given(
    scale=st.floats(min_value=0.5, max_value=1.5),
    ndays=st.integers(min_value=7, max_value=14),
)
@settings(max_examples=12, deadline=None)
def test_solve_matches_solve_many_one_column(scale, ndays):
    rng = np.random.default_rng(5)
    constits = ["M2", "S2", "K1"]
    t = _hourly_t(ndays, t0_days=730000.0)
    amps = {n: rng.uniform(0.2, 1.0) for n in constits}
    phases = {n: rng.uniform(0.0, 359.0) for n in constits}
    u = _synthetic_scalar(t, constits, amps, phases, 0.02, rng) * scale
    X = u[:, None]
    kw_many = {
        "lat": 45.0,
        "constit": constits,
        "nodal": False,
        "trend": False,
        "epoch": EPOCH,
        "verbose": False,
        "gpu": False,
    }
    kw_solve = {**kw_many, "method": "ols", "conf_int": "none"}
    om = solve_many(t, X, **kw_many)
    c = solve(t, u, **kw_solve)
    order = [list(om.name).index(n) for n in c.name]
    np.testing.assert_allclose(c.A, om.A[order, 0], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(c.g, om.g[order, 0], rtol=1e-10, atol=1e-10)


@given(
    ndays=st.integers(min_value=7, max_value=12),
    t0_offset=st.floats(min_value=700000.0, max_value=750000.0),
)
@settings(max_examples=10, deadline=None)
def test_epoch_representation_invariance(ndays, t0_offset):
    rng = np.random.default_rng(6)
    t_rel = np.arange(ndays * 24) / 24.0
    u = _synthetic_scalar(
        t_rel,
        ("M2", "S2"),
        {"M2": 0.9, "S2": 0.25},
        {"M2": 10.0, "S2": 5.0},
        0.02,
        rng,
    )
    kw = {
        "lat": 35.0,
        "constit": ["M2", "S2"],
        "method": "ols",
        "conf_int": "none",
        "nodal": False,
        "trend": False,
        "verbose": False,
    }
    c_epoch = solve(t_rel, u, epoch=EPOCH, **kw)
    (
        normalize_time(t_rel + t0_offset, epoch=EPOCH)
        - normalize_time(
            np.array([t0_offset]),
            epoch=EPOCH,
        )[0]
        + normalize_time(np.array([0.0]), epoch=EPOCH)[0]
    )
    # Equivalent internal times: days since python epoch vs days since EPOCH label.
    t_internal = normalize_time(t_rel, epoch=EPOCH)
    c_python = solve(t_internal, u, epoch="python", **kw)
    order = [list(c_epoch.name).index(n) for n in c_python.name]
    np.testing.assert_allclose(c_epoch.A, c_python.A[order], rtol=1e-9, atol=1e-9)


def _by_name_close(left, right, rtol, atol):
    assert set(left) == set(right)
    for name in left:
        np.testing.assert_allclose(left[name][0], right[name][0], rtol=rtol, atol=atol)
        d = (left[name][1] - right[name][1]) % 360
        d = min(d, 360 - d)
        assert d <= 1e-6 or np.isclose(
            left[name][1],
            right[name][1],
            rtol=rtol,
            atol=atol,
        )


@given(
    method=st.sampled_from(["ols", "robust"]),
    scale=st.floats(min_value=0.6, max_value=1.4),
)
@settings(max_examples=8, deadline=None)
def test_solve_matches_solve_many_A_g_by_name(method, scale):
    """OLS or tiny robust: scalar solve A/g equals solve_many column 0, by name."""
    rng = np.random.default_rng(7)
    constits = ["M2", "S2"]
    ndays = 3 if method == "robust" else 7
    t = _hourly_t(ndays, t0_days=730000.0)
    amps = {"M2": 1.0, "S2": 0.35}
    phases = {"M2": 20.0, "S2": 8.0}
    u = _synthetic_scalar(t, tuple(constits), amps, phases, 0.01, rng) * scale
    X = np.column_stack([u, 0.9 * u])
    kw = {
        "lat": 45.0,
        "constit": constits,
        "method": method,
        "nodal": False,
        "trend": False,
        "epoch": EPOCH,
        "verbose": False,
        "conf_int": "none",
        "gpu": False,
    }
    om = solve_many(t, X, **kw)
    c = solve(t, u, **kw)
    rtol = 1e-8 if method == "robust" else 1e-10
    _by_name_close(_A_g_by_name(c), _A_g_by_name(om, series=0), rtol=rtol, atol=1e-9)


@given(min_SNR=_MIN_SNR_SET, min_PE=_MIN_PE_SET)
@settings(max_examples=10, deadline=None)
def test_reconstruct_kept_constituents_meet_snr_pe(min_SNR, min_PE):
    """When linear CI is present, reconstruct keeps only rows with SNR/PE ≥ thresholds."""
    rng = np.random.default_rng(8)
    nt = 24 * 10
    t = np.arange(nt) / 24.0
    u = (
        np.cos(2 * np.pi * t / (12.42 / 24))
        + 0.4 * np.cos(2 * np.pi * t / (12.0 / 24))
        + 0.15 * np.cos(2 * np.pi * t / (23.93 / 24))
        + 0.05 * rng.standard_normal(nt)
    )
    coef = solve(
        t,
        u,
        lat=45,
        constit=["M2", "S2", "K1", "O1"],
        method="ols",
        conf_int="linear",
        epoch=EPOCH,
        verbose=False,
    )
    assume("A_ci" in coef)
    SNR = np.asarray(coef.SNR if "SNR" in coef else _SNR(coef), dtype=float)
    PE = np.asarray(coef.PE if "PE" in coef else _PE(coef), dtype=float)
    with np.errstate(invalid="ignore"):
        keep = np.logical_and(SNR >= min_SNR, PE >= min_PE)
    names = np.asarray(coef.name)
    kept = names[keep]
    if keep.any():
        assert np.all(SNR[keep] >= min_SNR)
        assert np.all(PE[keep] >= min_PE)
    a = reconstruct(t, coef, epoch=EPOCH, min_SNR=min_SNR, min_PE=min_PE, verbose=False)
    if keep.any():
        b = reconstruct(
            t,
            coef,
            epoch=EPOCH,
            constit=list(kept),
            min_SNR=0,
            min_PE=0,
            verbose=False,
        )
        np.testing.assert_allclose(a.h, b.h, rtol=1e-9, atol=1e-8)
    else:
        # Mean/trend only: subset with no harmonic rows is empty; match min_SNR=0
        # after dropping all names via a zeroed SNR/PE subset.
        sub = _subset_coef_scalar(coef, min_SNR, min_PE)
        b = reconstruct(t, sub, epoch=EPOCH, min_SNR=0, min_PE=0, verbose=False)
        np.testing.assert_allclose(a.h, b.h, rtol=1e-9, atol=1e-8)


@given(
    ndays=st.integers(min_value=5, max_value=10),
    noise=st.floats(min_value=0.0, max_value=0.04),
)
@settings(max_examples=10, deadline=None)
def test_order_constit_frequency_sorted_by_frq(ndays, noise):
    rng = np.random.default_rng(9)
    t = _hourly_t(ndays, t0_days=730000.0)
    constits = _FREQ_ORDER_CONSTIT
    amps = {n: rng.uniform(0.2, 1.0) for n in constits}
    phases = {n: rng.uniform(0.0, 359.0) for n in constits}
    u = _synthetic_scalar(t, constits, amps, phases, noise, rng)
    kw = {
        "lat": 42.0,
        "constit": list(constits),
        "method": "ols",
        "conf_int": "none",
        "nodal": False,
        "trend": False,
        "verbose": False,
        "epoch": EPOCH,
        "order_constit": "frequency",
        "gpu": False,
    }
    c = solve(t, u, **kw)
    frq = np.asarray(c.aux.frq)
    assert np.all(np.diff(frq) >= -1e-15)
    om = solve_many(t, u[:, None], **kw)
    frq_m = np.asarray(om.frq if "frq" in om else om.aux.frq)
    assert np.all(np.diff(frq_m) >= -1e-15)


@given(
    A_ref=st.floats(
        min_value=0.05,
        max_value=2.5,
        allow_nan=False,
        allow_infinity=False,
    ),
    g_ref=st.integers(min_value=0, max_value=359),
    r=st.floats(min_value=0.05, max_value=0.9, allow_nan=False, allow_infinity=False),
    phase_lag=st.integers(min_value=-40, max_value=40),
)
@settings(max_examples=30, deadline=None)
def test_infer_coupling_helper_A_i_is_r_times_A_ref(A_ref, g_ref, r, phase_lag):
    try:
        A_i, g_i = infer_coupling_amplitude_phase(
            A_ref,
            float(g_ref),
            r,
            float(phase_lag),
        )
    except ValueError:
        assume(False)
    np.testing.assert_allclose(A_i, r * A_ref, rtol=1e-12, atol=1e-12)
    d = (g_i - (g_ref - phase_lag)) % 360
    d = min(d, 360.0 - d)
    assert d < 1e-8


@given(min_SNR=_MIN_SNR_SET, min_PE=_MIN_PE_SET)
@settings(max_examples=8, deadline=None)
def test_reconstruct_many_snr_pe_keep_masks_per_series(min_SNR, min_PE):
    """When A_ci is present, reconstruct_many zeros failed (constit, series) independently."""
    rng = np.random.default_rng(11)
    nt = 24 * 3
    t = np.arange(nt) / 24.0
    u0 = (
        np.cos(2 * np.pi * t / (12.42 / 24))
        + 0.45 * np.cos(2 * np.pi * t / (12.0 / 24))
        + 0.04 * rng.standard_normal(nt)
    )
    u1 = (
        0.55 * np.cos(2 * np.pi * t / (12.42 / 24))
        + 0.08 * np.cos(2 * np.pi * t / (12.0 / 24))
        + 0.18 * rng.standard_normal(nt)
    )
    X = np.column_stack([u0, u1])
    om = solve_many(
        t,
        X,
        lat=45.0,
        constit=["M2", "S2"],
        method="ols",
        conf_int="linear",
        nodal=False,
        trend=False,
        epoch=EPOCH,
        verbose=False,
        gpu=False,
    )
    assume("A_ci" in om)
    E = np.asarray(om.A) ** 2
    N = (np.asarray(om.A_ci) / 1.96) ** 2
    SNR = E / N
    PE = 100 * E / np.nansum(E, axis=0, keepdims=True)
    with np.errstate(invalid="ignore"):
        keep = np.logical_and(SNR >= min_SNR, PE >= min_PE)
    assert keep.shape == (len(om.name), 2)
    for s in range(2):
        if keep[:, s].any():
            assert np.all(SNR[keep[:, s], s] >= min_SNR)
            assert np.all(PE[keep[:, s], s] >= min_PE)
    H = reconstruct_many(t, om, epoch=EPOCH, gpu=False, min_SNR=min_SNR, min_PE=min_PE)
    om_kept = Bunch(om)
    A_kept = np.array(om.A, copy=True, dtype=float)
    A_kept[~keep] = 0.0
    om_kept.A = A_kept
    H0 = reconstruct_many(t, om_kept, epoch=EPOCH, gpu=False, min_SNR=0, min_PE=0)
    np.testing.assert_allclose(H, H0, rtol=1e-9, atol=1e-8)


@given(
    ratio=st.floats(
        min_value=0.2,
        max_value=0.5,
        allow_nan=False,
        allow_infinity=False,
    ),
    phase_lag=st.floats(
        min_value=5.0,
        max_value=25.0,
        allow_nan=False,
        allow_infinity=False,
    ),
)
@settings(max_examples=8, deadline=None)
def test_solve_matches_solve_many_infer_by_name(ratio, phase_lag):
    """1-D infer=: scalar solve A/g equals solve_many column 0, matched by name."""
    rng = np.random.default_rng(12)
    ndays = 5
    t = _hourly_t(ndays, t0_days=730000.0)
    m2_amp, m2_phase = 1.0, 30.0
    s2_phase = (m2_phase - phase_lag) % 360
    u = _synthetic_scalar(
        t,
        ("M2", "S2"),
        {"M2": m2_amp, "S2": ratio * m2_amp},
        {"M2": m2_phase, "S2": s2_phase},
        0.01,
        rng,
    )
    infer = make_infer_config(
        table=[("S2", "M2", float(ratio), float(phase_lag))],
        approximate=False,
    )
    kw = {
        "lat": 45.0,
        "constit": ["M2"],
        "infer": infer,
        "method": "ols",
        "nodal": False,
        "trend": False,
        "epoch": EPOCH,
        "verbose": False,
        "conf_int": "none",
        "gpu": False,
    }
    om = solve_many(t, u[:, None], **kw)
    c = solve(t, u, **kw)
    _by_name_close(_A_g_by_name(c), _A_g_by_name(om, series=0), rtol=1e-8, atol=1e-8)


@pytest.mark.skipif(_cupy_importable(), reason="CuPy present")
def test_gpu_true_raises_without_cupy():
    t = np.arange(48) / 24.0
    u = np.cos(2 * np.pi * t / (12.42 / 24))
    with pytest.raises(RuntimeError, match="CuPy"):
        solve(
            t,
            u,
            lat=45.0,
            constit=["M2"],
            method="ols",
            conf_int="none",
            nodal=False,
            trend=False,
            verbose=False,
            epoch=EPOCH,
            gpu=True,
        )


@given(
    amp=st.floats(min_value=0.3, max_value=1.2),
    phase_deg=st.floats(min_value=0.0, max_value=359.0),
)
@settings(max_examples=8, deadline=None)
def test_solve_matches_solve_many_2d_lsmaj_by_name(amp, phase_deg):
    """2-D UV: scalar solve Lsmaj equals solve_many S=1 column, by name."""
    rng = np.random.default_rng(13)
    t = _hourly_t(7, t0_days=730000.0)
    u, v = _synthetic_uv(t, "M2", amp, phase_deg, 0.02, rng)
    U = u[:, None]
    V = v[:, None]
    kw = {
        "lat": 45.0,
        "constit": ["M2", "S2"],
        "method": "ols",
        "nodal": False,
        "trend": False,
        "epoch": EPOCH,
        "verbose": False,
        "conf_int": "none",
        "gpu": False,
    }
    om = solve_many(t, U, V, **kw)
    c = solve(t, u, v, **kw)
    left = _Lsmaj_by_name(c)
    right = _Lsmaj_by_name(om, series=0)
    assert set(left) == set(right)
    for name in left:
        np.testing.assert_allclose(left[name], right[name], rtol=1e-10, atol=1e-10)


@given(
    ndays=st.integers(min_value=5, max_value=8),
    n_gaps=st.integers(min_value=4, max_value=12),
)
@settings(max_examples=8, deadline=None)
def test_solve_many_gappy_ne_matches_dropped_row_ols(ndays, n_gaps):
    """solve_many gappy='ne' A matches OLS on the same series after dropping NaNs."""
    rng = np.random.default_rng(14)
    t = _hourly_t(ndays, t0_days=730000.0)
    constits = ["M2", "S2"]
    u = _synthetic_scalar(
        t,
        tuple(constits),
        {"M2": 1.0, "S2": 0.4},
        {"M2": 15.0, "S2": 40.0},
        0.02,
        rng,
    )
    ug = u.copy()
    idx = rng.choice(u.size, size=min(n_gaps, u.size // 4), replace=False)
    ug[idx] = np.nan
    kw = {
        "lat": 45.0,
        "constit": constits,
        "method": "ols",
        "nodal": False,
        "trend": False,
        "epoch": EPOCH,
        "verbose": False,
        "conf_int": "none",
        "gpu": False,
    }
    om = solve_many(t, ug[:, None], gappy="ne", **kw)
    c = solve(t, ug, **kw)
    _by_name_close(_A_g_by_name(c), _A_g_by_name(om, series=0), rtol=1e-8, atol=1e-8)
    valid = np.isfinite(ug)
    om_drop = solve_many(t[valid], ug[valid, None], **kw)
    _by_name_close(
        _A_g_by_name(om, series=0),
        _A_g_by_name(om_drop, series=0),
        rtol=1e-8,
        atol=1e-8,
    )


@given(
    ndays=st.integers(min_value=7, max_value=12),
    noise=st.floats(min_value=0.0, max_value=0.05),
)
@settings(max_examples=8, deadline=None)
def test_order_constit_pe_monotone_when_diagnostics(ndays, noise):
    """order_constit='PE' sorts by decreasing PE when linear diagnostics exist."""
    rng = np.random.default_rng(15)
    constits = ("M2", "S2", "K1")
    t = _hourly_t(ndays, t0_days=730000.0)
    amps = {n: rng.uniform(0.2, 1.0) for n in constits}
    phases = {n: rng.uniform(0.0, 359.0) for n in constits}
    u = _synthetic_scalar(t, constits, amps, phases, noise, rng)
    kw = {
        "lat": 42.0,
        "constit": list(constits),
        "method": "ols",
        "conf_int": "linear",
        "nodal": False,
        "trend": False,
        "verbose": False,
        "epoch": EPOCH,
        "order_constit": "PE",
        "gpu": False,
    }
    c = solve(t, u, **kw)
    assume("PE" in c)
    PE = np.asarray(c.PE, dtype=float)
    assert np.all(np.isfinite(PE))
    assert np.all(np.diff(PE) <= 1e-9)
    om = solve_many(t, u[:, None], **kw)
    assume("A_ci" in om)
    pe_many = np.asarray(_PE(om), dtype=float)
    if pe_many.ndim == 2:
        pe_many = pe_many[:, 0]
    assert np.all(np.diff(pe_many) <= 1e-9)


@given(mc_n=st.sampled_from([8, 12, 16]))
@settings(max_examples=6, deadline=None)
def test_mc_n_sets_nrlzn_and_finite_A_ci(mc_n):
    rng = np.random.default_rng(16)
    t = _hourly_t(7, t0_days=730000.0)
    u = _synthetic_scalar(
        t,
        ("M2", "S2"),
        {"M2": 1.0, "S2": 0.35},
        {"M2": 20.0, "S2": 8.0},
        0.03,
        rng,
    )
    kw = {
        "lat": 45.0,
        "constit": ["M2", "S2"],
        "method": "ols",
        "conf_int": "MC",
        "MC_n": mc_n,
        "nodal": False,
        "trend": False,
        "epoch": EPOCH,
        "verbose": False,
        "gpu": False,
    }
    c = solve(t, u, **kw)
    assert c.aux.opt.nrlzn == mc_n
    assert "A_ci" in c
    assert np.all(np.isfinite(c.A_ci))
    assert np.all(c.A_ci >= 0)
    om = solve_many(t, u[:, None], **kw)
    assert "A_ci" in om
    A_ci = np.asarray(om.A_ci)
    assert np.all(np.isfinite(A_ci))
    assert np.all(A_ci >= 0)


@given(constits=_CONSTIT_SET)
@settings(max_examples=8, deadline=None)
def test_summary_and_to_text_nonempty_contain_name(constits):
    rng = np.random.default_rng(17)
    t = _hourly_t(5, t0_days=730000.0)
    amps = {n: rng.uniform(0.3, 1.0) for n in constits}
    phases = {n: rng.uniform(0.0, 359.0) for n in constits}
    u = _synthetic_scalar(t, constits, amps, phases, 0.02, rng)
    coef = solve(t, u, constit=list(constits), **_solve_kw(epoch=EPOCH))
    s = summary(coef, print=False)
    txt = to_text(coef)
    assert isinstance(s, str) and s.strip()
    assert isinstance(txt, str) and txt.strip()
    name0 = str(np.asarray(coef.name)[0]).strip()
    assert name0 in s
    assert name0 in txt


def _A_ci_by_name(coef, series=None):
    names = [str(n) for n in np.asarray(coef.name)]
    A_ci = np.asarray(coef.A_ci)
    if series is not None:
        A_ci = A_ci[:, series]
    return {n: float(A_ci[i]) for i, n in enumerate(names)}


@given(
    ndays=st.integers(min_value=5, max_value=10),
    noise=st.floats(min_value=0.01, max_value=0.06),
)
@settings(max_examples=8, deadline=None)
def test_white_linear_finite_A_ci_solve_matches_many(ndays, noise):
    """white=True + conf_int='linear': finite A_ci; solve_many matches solve by name."""
    rng = np.random.default_rng(18)
    constits = ["M2", "S2"]
    t = _hourly_t(ndays, t0_days=730000.0)
    u = _synthetic_scalar(
        t,
        tuple(constits),
        {"M2": 1.0, "S2": 0.35},
        {"M2": 20.0, "S2": 8.0},
        noise,
        rng,
    )
    kw = {
        "lat": 45.0,
        "constit": constits,
        "method": "ols",
        "conf_int": "linear",
        "white": True,
        "nodal": False,
        "trend": False,
        "epoch": EPOCH,
        "verbose": False,
        "gpu": False,
    }
    c = solve(t, u, **kw)
    assert "A_ci" in c
    assert np.all(np.isfinite(c.A_ci))
    assert np.all(np.asarray(c.A_ci) >= 0)
    om = solve_many(t, u[:, None], **kw)
    assert "A_ci" in om
    A_ci_m = np.asarray(om.A_ci)
    assert np.all(np.isfinite(A_ci_m))
    assert np.all(A_ci_m >= 0)
    left = _A_ci_by_name(c)
    right = _A_ci_by_name(om, series=0)
    assert set(left) == set(right)
    for name in left:
        np.testing.assert_allclose(left[name], right[name], rtol=0.02, atol=1e-4)


@given(
    mode=st.sampled_from(
        [
            {"nodal": "linear_time", "phase": "Greenwich"},
            {"nodal": True, "phase": "linear_time"},
            {"nodal": "linear_time", "phase": "linear_time"},
        ],
    ),
    ndays=st.integers(min_value=5, max_value=9),
)
@settings(max_examples=9, deadline=None)
def test_nodal_phase_linear_time_finite_A_vs_default(mode, ndays):
    """nodal/phase linear_time: finite A >= 0; loose parity vs default nodal by name."""
    rng = np.random.default_rng(19)
    constits = ["M2", "S2"]
    t = _hourly_t(ndays, t0_days=730000.0)
    u = _synthetic_scalar(
        t,
        tuple(constits),
        {"M2": 1.0, "S2": 0.4},
        {"M2": 15.0, "S2": 40.0},
        0.02,
        rng,
    )
    base_kw = {
        "lat": 45.0,
        "constit": constits,
        "method": "ols",
        "conf_int": "none",
        "trend": False,
        "epoch": EPOCH,
        "verbose": False,
        "gpu": False,
    }
    c_def = solve(t, u, nodal=True, phase="Greenwich", **base_kw)
    c_lt = solve(t, u, **mode, **base_kw)
    assert np.all(np.isfinite(c_lt.A))
    assert np.all(np.asarray(c_lt.A) >= 0)
    left = _A_g_by_name(c_def)
    right = _A_g_by_name(c_lt)
    assert set(left) == set(right)
    for name in left:
        np.testing.assert_allclose(left[name][0], right[name][0], rtol=0.15, atol=0.05)
