"""
Optional GPU (CuPy) array-module backend for UTide.

CPU (NumPy) is always available; the GPU path requires CuPy and a working
CUDA device, and is strictly opt-in via ``solve(..., gpu=True)``. This module
never imports cupy unless the GPU is actually requested, so importing utide on
a machine without CuPy has zero cost and zero risk.
"""

import warnings

import numpy as np

_cupy = None
_checked = False
_import_error = None


def warn_gpu_fallback(reason, stacklevel=3):
    """Emit a visible warning when ``gpu=True`` but execution uses NumPy."""
    warnings.warn(
        f"gpu=True requested but using CPU fallback: {reason}",
        UserWarning,
        stacklevel=stacklevel,
    )


def gpu_available():
    """Return True if CuPy is installed and a CUDA device is usable."""
    try:
        get_xp(True)
    except RuntimeError:
        return False
    return True


def get_xp(gpu):
    """Return the array module to use: ``numpy`` for CPU, ``cupy`` for GPU.

    Raises a clear ``RuntimeError`` if ``gpu`` is True but CuPy / a CUDA
    device is not available.
    """
    global _cupy, _checked, _import_error
    if not gpu:
        return np
    if not _checked:
        _checked = True
        try:
            import cupy as cp

            # Touch the device so a missing driver/toolkit fails loudly here.
            cp.cuda.runtime.getDeviceCount()
            _cupy = cp
        except Exception as e:  # noqa: BLE001
            _cupy = None
            _import_error = e
    if _cupy is None:
        raise RuntimeError(
            "solve(gpu=True) requires CuPy with a working CUDA device, e.g. "
            "`pip install cupy-cuda12x`.  CuPy import / device check failed: "
            f"{_import_error!r}",
        )
    return _cupy


def _is_cupy_array(a):
    return type(a).__module__.split(".")[0] == "cupy"


def asnumpy(a):
    """Return ``a`` as a host NumPy array, whether it is numpy or cupy."""
    if _is_cupy_array(a):
        return a.get()
    return np.asarray(a)


def is_gpu_array(a):
    return _is_cupy_array(a)


def get_array_module(*arrays):
    """Return ``cupy`` if any argument is a cupy array, else ``numpy``.

    Lets a function be written once and run on either backend, dispatching on
    the array type of its inputs. cupy is imported only if an input is already
    a device array (so it must be available).
    """
    for a in arrays:
        if _is_cupy_array(a):
            import cupy

            return cupy
    return np


_DEG2RAD = np.pi / 180.0


def get_xp_for_ngflgs(want_gpu, ngflgs, reason):
    """Return ``(xp, use_gpu)``; warn and use NumPy when the basis is host-only."""
    from ._harmonics_xp import gpu_supported

    use_gpu = bool(want_gpu) and gpu_supported(ngflgs)
    if want_gpu and not use_gpu:
        warn_gpu_fallback(reason, stacklevel=4)
    return get_xp(use_gpu), use_gpu


def ap_am_from_ellipse(xp, Lsmaj, Lsmin, theta, g):
    """Complex (ap, am) from 2-D ellipse parameters (degrees)."""
    Lsmaj = xp.asarray(Lsmaj)
    Lsmin = xp.asarray(Lsmin)
    theta = xp.asarray(theta)
    g = xp.asarray(g)
    ap = 0.5 * (Lsmaj + Lsmin) * xp.exp(1j * (theta - g) * _DEG2RAD)
    am = 0.5 * (Lsmaj - Lsmin) * xp.exp(1j * (theta + g) * _DEG2RAD)
    return ap, am


def ap_am_from_amp_phase(xp, A, g):
    """Complex (ap, am) from scalar amplitude and phase (degrees)."""
    ap = 0.5 * xp.asarray(A) * xp.exp(-1j * xp.asarray(g) * _DEG2RAD)
    return ap, xp.conj(ap)


def ap_am_from_coef(xp, coef, twodim, ind=None):
    """Complex (ap, am) from a solve/solve_many coefficient mapping."""
    if twodim:
        Lsmaj, Lsmin, theta, g = coef["Lsmaj"], coef["Lsmin"], coef["theta"], coef["g"]
        if ind is not None:
            Lsmaj, Lsmin, theta, g = Lsmaj[ind], Lsmin[ind], theta[ind], g[ind]
        return ap_am_from_ellipse(xp, Lsmaj, Lsmin, theta, g)
    A, g = coef["A"], coef["g"]
    if ind is not None:
        A, g = A[ind], g[ind]
    return ap_am_from_amp_phase(xp, A, g)


def ap_am_from_m(xp, m, nNR, nR):
    """Unpack LS coefficients ``[ap_NR, am_NR, ap_R, am_R, ...]`` into (ap, am)."""
    m = xp.asarray(m)
    if nR:
        cat = xp.hstack if m.ndim == 1 else xp.vstack
        ap = cat((m[:nNR], m[2 * nNR : 2 * nNR + nR]))
        i0 = 2 * nNR + nR
        am = cat((m[nNR : 2 * nNR], m[i0 : i0 + nR]))
        return ap, am
    return m[:nNR], m[nNR : 2 * nNR]


def xy_from_ap_am(xp, ap, am, twodim):
    """Cosine/sine coefficients (Xu, Yu, Xv, Yv); Xv/Yv are None when scalar."""
    Xu = xp.real(ap + am)
    Yu = -xp.imag(ap - am)
    if not twodim:
        return Xu, Yu, None, None
    return Xu, Yu, xp.imag(ap + am), xp.real(ap - am)


def infer_coupled_ap_am(xp, ap, am, cnstit, nNR):
    """Inferred (ap, am) from reference rows via ``Rp`` / ``Rm``."""
    nI = sum(ref.nI for ref in cnstit.R)
    if ap.ndim > 1:
        ap_i = xp.empty((nI, ap.shape[1]), dtype=ap.dtype)
        am_i = xp.empty((nI, am.shape[1]), dtype=am.dtype)
    else:
        ap_i = xp.empty((nI,), dtype=ap.dtype)
        am_i = xp.empty((nI,), dtype=am.dtype)
    ind = 0
    for k, ref in enumerate(cnstit.R):
        rp = xp.asarray(ref.I.Rp)
        rm = xp.asarray(ref.I.Rm)
        if ap.ndim > 1:
            rp = rp.reshape((-1, 1))
            rm = rm.reshape((-1, 1))
        n = ref.nI
        ap_i[ind : ind + n] = rp * ap[nNR + k]
        am_i[ind : ind + n] = rm * am[nNR + k]
        ind += n
    return ap_i, am_i


def harmonic_sum(xp, E, ap, am):
    """``E @ ap + conj(E) @ am`` on the active array module."""
    return E @ xp.asarray(ap) + E.conj() @ xp.asarray(am)


def energy_noise(xp, twodim, coef):
    """Constituent energy ``E`` and CI noise ``N`` (``N`` is None without CI)."""
    if twodim:
        E = xp.asarray(coef["Lsmaj"]) ** 2 + xp.asarray(coef["Lsmin"]) ** 2
        if "Lsmaj_ci" in coef and "Lsmin_ci" in coef:
            N = (xp.asarray(coef["Lsmaj_ci"]) / 1.96) ** 2 + (
                xp.asarray(coef["Lsmin_ci"]) / 1.96
            ) ** 2
        else:
            N = None
    else:
        E = xp.asarray(coef["A"]) ** 2
        N = (xp.asarray(coef["A_ci"]) / 1.96) ** 2 if "A_ci" in coef else None
    return E, N
