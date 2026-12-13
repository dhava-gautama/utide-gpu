"""
Algebraic invariants and numerical counterexamples for UTide OLS / infer / gappy.

This module records identities that ``solve`` / ``solve_many`` rely on, plus
small explicit failures (ill-conditioning) — numpy only, no GPU.

**Proved (exact in real arithmetic, checked numerically):**

1. Masked normal equations for gappy ``ne`` match row-compressed ``A[mask].T @ A[mask]``.
2. ``numpy.linalg.lstsq`` residuals are orthogonal to the column space of ``A``.
3. Post-solve infer coupling ``ap_i = Rp * ap_ref`` yields ``A_i = r A_ref`` and
   ``g_i = g_ref - phase_offset (mod 360)`` when ``E_inf = Rp * E_ref`` on the basis.

**Documented counterexamples (not bugs):**

4. Very close constituent frequencies on short records → huge ``cond(A)``; coefficients
   are not uniquely determined by small residuals (Rayleigh / rank deficiency).

5. (Optional) FP32 ``(t - tref)`` over ~century spans loses slope/trend digits vs FP64.
"""

from __future__ import annotations

import numpy as np

from .ellipse_params import ut_cs2cep

__all__ = [
    "masked_normal_gram",
    "compressed_normal_gram",
    "lstsq_normal_equation_residual",
    "infer_coupling_amplitude_phase",
    "etilp_from_basis_ratio",
    "close_frequency_design",
    "fp32_century_trend_slope_error",
]


def masked_normal_gram(A: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """
    Gram matrix for weighted LS with diagonal mask (``solve_many`` gappy ``ne``).

    For one column of gaps, this is ``sum_t mask_t conj(a_t) a_t^T``, equivalent to
    ``A[mask].conj().T @ A[mask]`` (dropped invalid rows).
    """
    mask = np.asarray(mask, dtype=bool)
    w = mask.astype(A.real.dtype)
    return (A.conj() * w[:, np.newaxis]).T @ A


def compressed_normal_gram(A: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Gram from physically dropping masked-out rows."""
    return A[mask].conj().T @ A[mask]


def lstsq_normal_equation_residual(
    A: np.ndarray,
    b: np.ndarray,
    x: np.ndarray | None = None,
) -> np.ndarray:
    """``A.conj().T @ (b - A x)``; zero when ``x`` comes from ``numpy.linalg.lstsq``."""
    if x is None:
        x, *_ = np.linalg.lstsq(A, b, rcond=None)
    return A.conj().T @ (b - A @ x)


def _ap_from_scalar_amplitude_phase(A: float, g_deg: float) -> complex:
    """Positive-frequency complex coefficient consistent with ``ut_cs2cep``."""
    g = np.deg2rad(g_deg)
    ap = float(A) * np.exp(-1j * g)
    Xu, Yu = np.real(ap), -np.imag(ap)
    A_out, _, _, g_out = ut_cs2cep(np.array([Xu]), np.array([Yu]))
    # Sanity: round-trip must match within float noise
    if abs(A_out[0] - A) > 1e-12 or abs((g_out[0] - g_deg) % 360) > 1e-9:
        raise ValueError("internal ap convention mismatch")
    return ap


def infer_coupling_amplitude_phase(
    A_ref: float,
    g_ref_deg: float,
    r: float,
    phase_offset_deg: float,
) -> tuple[float, float]:
    """
    Inferred scalar amplitude and phase from reference, matching ``_solve.py``.

    ``Rp = r * exp(i * phase_offset_deg)`` (degrees → radians) is applied as
    ``ap_i = Rp * ap_ref`` before ``ut_cs2cep``. ``phase_offset_deg`` is the infer
    table lag: inferred phase ≈ reference phase minus this offset (mod 360).
    """
    Rp = float(r) * np.exp(1j * np.deg2rad(phase_offset_deg))
    ap_ref = _ap_from_scalar_amplitude_phase(A_ref, g_ref_deg)
    ap_i = Rp * ap_ref
    Xu, Yu = np.real(ap_i), -np.imag(ap_i)
    A_i, _, _, g_i = ut_cs2cep(np.array([Xu]), np.array([Yu]))
    return float(A_i[0]), float(g_i[0])


def etilp_from_basis_ratio(
    E_ref: np.ndarray,
    r: float,
    phase_offset_deg: float,
) -> np.ndarray:
    """
    Infer column ``E_ref * (1 + q)`` when ``E_inf / E_ref = Rp`` (single harmonic).

    With ``E_inf = Rp * E_ref``, ``q = Rp - 1`` and ``etilp = E_ref * (1 + q) = E_inf``.
    """
    Rp = float(r) * np.exp(1j * np.deg2rad(phase_offset_deg))
    return E_ref * (1.0 + (Rp - 1.0))


def close_frequency_design(
    n: int,
    omega1: float,
    omega2: float,
    t: np.ndarray | None = None,
    *,
    real_cosines: bool = False,
) -> tuple[np.ndarray, float]:
    """
    Two close-frequency columns; returns ``(A, cond)``.

    With ``real_cosines=True``, uses ``cos(omega_k t)`` (scalar tide superposition).
    """
    if t is None:
        t = np.arange(n, dtype=float) / 24.0
    if real_cosines:
        A = np.column_stack([np.cos(omega1 * t), np.cos(omega2 * t)])
    else:
        E1 = np.exp(1j * omega1 * t)
        E2 = np.exp(1j * omega2 * t)
        A = np.column_stack([E1, E2])
    cond = float(np.linalg.cond(A))
    return A, cond


def fp32_century_trend_slope_error(
    years: float = 100.0,
    n_hourly: int = 8760 * 100,
    epoch_days: float = 730_000.0,
    slope_true: float = 1e-7,
) -> float:
    """
      Relative error in least-squares slope from FP32 time axis vs FP64.

      Uses a large ``epoch_days`` origin and hourly ``cumsum`` in float32 (as in
    long day-count series): many repeated timesteps make ``(t - tref)`` a poor
    trend regressor compared to float64 ``arange`` time.
    """
    n = int(n_hourly)
    step = np.float32(1.0 / 24.0)
    t32 = np.float32(epoch_days) + np.cumsum(np.full(n, step, dtype=np.float32))
    t32 = t32.astype(np.float64)
    tref32 = float(np.float32(0.5) * (t32[0] + t32[-1]))
    tc32 = t32 - tref32

    t64 = epoch_days + np.arange(n, dtype=np.float64) / 24.0
    tref64 = 0.5 * (t64[0] + t64[-1])
    tc64 = t64 - tref64

    y = slope_true * tc64
    B64 = np.column_stack([np.ones(n), tc64])
    B32 = np.column_stack([np.ones(n), tc32])
    slope64 = float(np.linalg.lstsq(B64, y, rcond=None)[0][1])
    slope32 = float(np.linalg.lstsq(B32, y, rcond=None)[0][1])
    return abs(slope32 - slope64) / abs(slope64)
