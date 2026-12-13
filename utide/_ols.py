"""Complete OLS and Gram helpers for harmonic bases.

Pure helpers used by ``solve`` / ``solve_many``. No public solve entry points
and no option validators. FUV kernels stay in ``_harmonics_xp``.
"""

import numpy as np

from ._harmonics_xp import (
    _FUV_GRAM_TILE,
    ut_E_xp,
    ut_ols_gram_rhs_xp,
)


def _pack_harmonic_basis(
    xp,
    E,
    trend_col=None,
    include_mean=True,
    etilp=None,
    etilm=None,
):
    """``B = [E, conj(E), (etilp, conj(etilm)), (ones), (trend)]`` when CI/infer/robust need ``B``."""
    parts = [E, E.conj()]
    if etilp is not None:
        parts.extend((etilp, xp.conj(etilm)))
    nt = E.shape[0]
    rd = E.real.dtype
    if include_mean:
        parts.append(xp.ones((nt, 1), dtype=rd))
    if trend_col is not None:
        parts.append(xp.reshape(trend_col, (nt, 1)).astype(rd, copy=False))
    return xp.hstack(parts)


def _ols_rhs_from_E(xp, E, X, trend_col=None, include_mean=True):
    """``B^H X`` for ``B = [E, conj(E), ones?, trend?]`` (rhs only).

    Real ``X`` uses one ``E.T @ x`` (then conjugate) instead of ``E.conj()`` copy.
    """
    nt, n = E.shape
    Xc = xp.asarray(X)
    one_d = Xc.ndim == 1
    x_complex = bool(np.issubdtype(np.dtype(Xc.dtype), np.complexfloating))
    if not x_complex:
        if one_d:
            Xv = Xc.reshape(-1).astype(E.real.dtype, copy=False)
        else:
            Xv = Xc.astype(E.real.dtype, copy=False)
        ET = E.T @ Xv
        n_extra = int(bool(include_mean)) + int(trend_col is not None)
        nm = 2 * n + n_extra
        if one_d:
            rhs = xp.empty((nm,), dtype=E.dtype)
            rhs[:n] = xp.conj(ET)
            rhs[n : 2 * n] = ET
            col = 2 * n
            if include_mean:
                rhs[col] = Xv.sum()
                col += 1
            if trend_col is not None:
                tau = xp.reshape(trend_col, (nt,)).astype(E.real.dtype, copy=False)
                rhs[col] = tau @ Xv
            return rhs
        rhs = xp.empty((nm, Xv.shape[1]), dtype=E.dtype)
        rhs[:n] = xp.conj(ET)
        rhs[n : 2 * n] = ET
        col = 2 * n
        if include_mean:
            rhs[col] = Xv.sum(axis=0)
            col += 1
        if trend_col is not None:
            tau = xp.reshape(trend_col, (nt,)).astype(E.real.dtype, copy=False)
            rhs[col] = tau @ Xv
        return rhs
    if one_d:
        Xc = Xc.reshape(-1, 1)
    n_rhs = Xc.shape[1]
    n_extra = int(bool(include_mean)) + int(trend_col is not None)
    nm = 2 * n + n_extra
    rhs = xp.empty((nm, n_rhs), dtype=E.dtype)
    rhs[:n] = E.conj().T @ Xc
    rhs[n : 2 * n] = E.T @ Xc
    col = 2 * n
    if include_mean:
        rhs[col] = Xc.sum(axis=0)
        col += 1
    if trend_col is not None:
        tau = xp.reshape(trend_col, (nt,)).astype(E.real.dtype, copy=False)
        rhs[col] = tau @ Xc
    if one_d:
        rhs = rhs[:, 0]
    return rhs


def _ols_gram_rhs_from_E(xp, E, X, trend_col=None, include_mean=True):
    """Gram/rhs for ``B = [E, conj(E), ones?, trend?]`` without forming ``B``.

    Complex coefficient order matches packed ``B``: ``[ap, am, mean?, slope?]``.
    ``E^H [E, conj(E), X]`` is one GEMM on ``(n × nt)`` rather than ``B^H B``
    on ``(2n+k × nt)``.
    """
    nt, n = E.shape
    Xc = xp.asarray(X, dtype=E.dtype)
    one_d = Xc.ndim == 1
    if one_d:
        Xc = Xc.reshape(-1, 1)
    n_rhs = Xc.shape[1]
    n_extra = int(bool(include_mean)) + int(trend_col is not None)
    nm = 2 * n + n_extra

    # Fused: (n, nt) @ (nt, 2n + n_rhs) — smaller left operand than B^H B.
    right = xp.concatenate((E, E.conj(), Xc), axis=1)
    fused = E.conj().T @ right
    G11 = fused[:, :n]
    G12 = fused[:, n : 2 * n]
    rhs_E = fused[:, 2 * n :]

    G = xp.empty((nm, nm), dtype=E.dtype)
    rhs = xp.empty((nm, n_rhs), dtype=E.dtype)
    G[:n, :n] = G11
    G[:n, n : 2 * n] = G12
    G[n : 2 * n, :n] = G12.conj().T
    G[n : 2 * n, n : 2 * n] = G11.conj()
    rhs[:n] = rhs_E
    rhs[n : 2 * n] = E.T @ Xc

    col = 2 * n
    if include_mean:
        sE = E.sum(axis=0)
        G[:n, col] = sE.conj()
        G[n : 2 * n, col] = sE
        G[col, :n] = sE
        G[col, n : 2 * n] = sE.conj()
        G[col, col] = nt
        rhs[col] = Xc.sum(axis=0)
        col += 1
    if trend_col is not None:
        tau = xp.reshape(trend_col, (nt,)).astype(E.real.dtype, copy=False)
        EHtau = E.conj().T @ tau
        ETtau = E.T @ tau
        G[:n, col] = EHtau
        G[n : 2 * n, col] = ETtau
        G[col, :n] = EHtau.conj()
        G[col, n : 2 * n] = ETtau.conj()
        if include_mean:
            s_tau = tau.sum()
            mean_idx = 2 * n
            G[mean_idx, col] = s_tau
            G[col, mean_idx] = s_tau
        G[col, col] = tau @ tau
        rhs[col] = tau @ Xc

    G = 0.5 * (G + G.conj().T)
    if one_d:
        rhs = rhs[:, 0]
    return G, rhs


def _complete_ols_from_E(xp, E, X, trend_col=None, include_mean=True, use_ne=True):
    """OLS on ``[E, conj(E), mean?, trend?]`` without allocating full ``B`` when NE works."""
    if use_ne:
        try:
            G, rhs = _ols_gram_rhs_from_E(xp, E, X, trend_col, include_mean)
            xp.linalg.cholesky(G)
            return xp.linalg.solve(G, rhs)
        except Exception:  # noqa: BLE001  (LinAlgError, backend-dependent)
            pass
    B = _pack_harmonic_basis(xp, E, trend_col, include_mean)
    return _complete_ols(xp, B, X, use_ne=False)


def _ols_gram_rhs_tiled_E(
    xp,
    t,
    tref,
    frq,
    lind,
    lat,
    ngflgs,
    X,
    trend_col=None,
    include_mean=True,
    precision="double",
):
    """Accumulate Gram/rhs from tiles of ``E`` (no full ``(nt x nc)`` allocation)."""
    nt = int(xp.atleast_1d(t).size)
    G = rhs = None
    for s in range(0, nt, _FUV_GRAM_TILE):
        sl = slice(s, min(s + _FUV_GRAM_TILE, nt))
        E = ut_E_xp(xp, t[sl], tref, frq, lind, lat, ngflgs, precision=precision)
        tau = None if trend_col is None else trend_col[sl]
        Gt, rt = _ols_gram_rhs_from_E(xp, E, X[sl], tau, include_mean)
        G = Gt if G is None else G + Gt
        rhs = rt if rhs is None else rhs + rt
    G = 0.5 * (G + G.conj().T)
    return G, rhs


def _complete_ols_gpu_from_fuv(
    xp,
    t,
    tref,
    frq,
    lind,
    lat,
    ngflgs,
    X,
    trend_col=None,
    include_mean=True,
    precision="double",
):
    """GPU complete OLS: fused FUV Gram, else tiled E, else ``None`` (caller builds E)."""
    pair = ut_ols_gram_rhs_xp(
        xp,
        t,
        tref,
        frq,
        lind,
        lat,
        ngflgs,
        X,
        trend_col=trend_col,
        include_mean=include_mean,
        precision=precision,
    )
    try:
        if pair is None:
            G, rhs = _ols_gram_rhs_tiled_E(
                xp,
                t,
                tref,
                frq,
                lind,
                lat,
                ngflgs,
                X,
                trend_col,
                include_mean,
                precision,
            )
        else:
            G, rhs = pair[0], pair[1]
        xp.linalg.cholesky(G)
        return xp.linalg.solve(G, rhs)
    except Exception:  # noqa: BLE001
        return None


def _complete_ols(xp, B, X, use_ne=True):
    """Complete (unmasked) OLS: Gram NE ``G m = B^H X``, else QR ``lstsq``.

    Complex ``B`` uses the same convention as gappy ``ne`` (``B.conj().T @ B``).
    ``X`` is ``(nt,)`` or ``(nt, S)``. NE is gated by Cholesky of ``G``; a
    rank-deficient or non-PD Gram falls back to ``xp.linalg.lstsq``.
    ``G`` is hermitized (``(G+G^H)/2``) so roundoff does not spuriously trip
    Cholesky; this does not SPD-nudge eigenvalues.
    """
    if use_ne:
        try:
            G = B.conj().T @ B
            G = 0.5 * (G + G.conj().T)
            xp.linalg.cholesky(G)
            return xp.linalg.solve(G, B.conj().T @ X)
        except Exception:  # noqa: BLE001  (LinAlgError, backend-dependent)
            pass
    try:
        return xp.linalg.lstsq(B, X, rcond=None)[0]
    except TypeError:
        return xp.linalg.lstsq(B, X)[0]
