"""
Formal numpy checks for M8 algebraic invariants vs documented counterexamples.

See ``utide._invariants`` module docstring for what is proved vs illustrative failure.
"""

from __future__ import annotations

import numpy as np

from utide._invariants import (
    close_frequency_design,
    compressed_normal_gram,
    etilp_from_basis_ratio,
    fp32_century_trend_slope_error,
    infer_coupling_amplitude_phase,
    lstsq_normal_equation_residual,
    masked_normal_gram,
)


def test_masked_gram_matches_dropped_rows_for_gappy_ne():
    """Masked NE Gram == compressing invalid rows (``solve_many`` gappy='ne' idea)."""
    rng = np.random.default_rng(42)
    n, p = 48, 5
    Ar = rng.standard_normal((n, p))
    Ai = rng.standard_normal((n, p))
    A = Ar + 1j * Ai
    mask = rng.random(n) > 0.25

    G_mask = masked_normal_gram(A, mask)
    G_drop = compressed_normal_gram(A, mask)
    np.testing.assert_allclose(G_mask, G_drop, rtol=0, atol=1e-14)

    b = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    w = mask.astype(float)
    rhs_mask = (A.conj() * w[:, np.newaxis]).T @ b
    rhs_drop = A[mask].conj().T @ b[mask]
    np.testing.assert_allclose(rhs_mask, rhs_drop, rtol=0, atol=1e-14)


def test_lstsq_residual_orthogonal_to_columns():
    rng = np.random.default_rng(0)
    for _ in range(3):
        n, p = rng.integers(20, 60), rng.integers(3, 10)
        A = rng.standard_normal((n, p)) + 1j * rng.standard_normal((n, p))
        b = rng.standard_normal(n) + 1j * rng.standard_normal(n)
        res = lstsq_normal_equation_residual(A, b)
        np.testing.assert_allclose(res, 0, atol=1e-10)


def test_infer_coupling_identity_one_harmonic():
    """``E_inf = Rp * E_ref`` + ``ap_i = Rp * ap_ref`` → amplitude/phase ratios."""
    A_ref, g_ref = 1.25, 42.0
    r, phase_lag = 0.38, 19.5
    n = 240
    t = np.arange(n, dtype=float) / 24.0
    f_cpd = 1.9322736  # M2-ish; t in days → phase = 2π f t
    omega = 2 * np.pi * f_cpd
    E_ref = np.exp(1j * omega * t)

    E_inf = etilp_from_basis_ratio(E_ref, r, phase_lag)
    Rp = r * np.exp(1j * np.deg2rad(phase_lag))
    np.testing.assert_allclose(E_inf, Rp * E_ref, rtol=1e-14)

    A_inf, g_inf = infer_coupling_amplitude_phase(A_ref, g_ref, r, phase_lag)
    np.testing.assert_allclose(A_inf, r * A_ref, rtol=1e-12)
    delta = (g_inf - (g_ref - phase_lag)) % 360
    delta = min(delta, 360 - delta)
    assert delta < 1e-9

    # Synthetic: coupled signal; lstsq on [E_ref, E_inf] tracks separate amplitudes.
    u = A_ref * np.cos(omega * t - np.deg2rad(g_ref)) + (r * A_ref) * np.cos(
        omega * t - np.deg2rad(g_ref - phase_lag),
    )
    B = np.column_stack(
        [np.real(E_ref), np.imag(E_ref), np.real(E_inf), np.imag(E_inf)],
    )
    coef, *_ = np.linalg.lstsq(B, u, rcond=None)
    # Fourth column mostly redundant with second when frequencies match; check ref part.
    assert coef[0] > 0.5


def test_close_frequencies_ill_conditioned_rayleigh_counterexample():
    """
    Short record + tiny frequency separation → huge cond(A); coefficients trade off.

    Illustrates why ``constit='auto'`` with very small ``lor`` can be rank-deficient.

    Recorded numbers (this fixture): ``n=72``, ``Δf=1e-9`` cpd,
    ``cond(A)≈1.86×10⁸``, yet two coefficient vectors differ by >5% while
    agreeing on the synthetic signal to <1%.
    """
    n = 72  # 3 days hourly
    t = np.arange(n, dtype=float) / 24.0
    f1 = 1.9322736
    f2 = f1 + 1.0e-9  # cpd; 3-day window → cond(A) > 10⁸ (documented in test body)
    omega1, omega2 = 2 * np.pi * f1, 2 * np.pi * f2
    A, cond = close_frequency_design(n, omega1, omega2, t=t, real_cosines=True)

    assert cond > 1e8, f"expected ill-conditioning, got cond={cond:.3e}"

    c_true = np.array([1.0, 0.35])
    y = A @ c_true
    c_fit, *_ = np.linalg.lstsq(A, y, rcond=None)
    rel_res = float(np.linalg.norm(y - A @ c_fit) / np.linalg.norm(y))
    assert rel_res < 1e-9

    # Same low-dimensional signal admits distinct coefficient vectors (Rayleigh ambiguity).
    _, s, vh = np.linalg.svd(A, full_matrices=False)
    c_alt = c_fit + (0.01 / s[-1]) * vh[-1]
    signal_slip = float(np.linalg.norm(A @ c_fit - A @ c_alt) / np.linalg.norm(y))
    assert signal_slip < 0.01
    assert not np.allclose(c_fit, c_alt, rtol=0.05, atol=0.05)


def test_fp32_century_trend_loses_digits_vs_fp64():
    rel = fp32_century_trend_slope_error(n_hourly=8760 * 40)
    assert rel > 1e-3
