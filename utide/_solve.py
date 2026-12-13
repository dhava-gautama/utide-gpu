"""
Central module for calculating the tidal amplitudes, phases, etc.
"""

import hashlib
from collections import OrderedDict

import numpy as np

from ._backend import (
    ap_am_from_m,
    asnumpy,
    energy_noise,
    get_xp_for_ngflgs,
    infer_coupled_ap_am,
    is_gpu_array,
    xy_from_ap_am,
)
from ._harmonics_xp import ut_E_xp
from ._ols import (
    _complete_ols,
    _complete_ols_from_E,
    _complete_ols_gpu_from_fuv,
    _pack_harmonic_basis,
)
from ._ols import (
    _ols_gram_rhs_from_E as _ols_gram_rhs_from_E,
)
from ._ols import (
    _ols_gram_rhs_tiled_E as _ols_gram_rhs_tiled_E,
)
from ._ols import (
    _ols_rhs_from_E as _ols_rhs_from_E,
)
from ._opts import (
    validate_chunk_size,
    validate_conf_int,
    validate_constit,
    validate_epoch,
    validate_gappy,
    validate_gpu,
    validate_gpu_precision,
    validate_infer,
    validate_lat_bin,
    validate_mc_n,
    validate_method,
    validate_nodal,
    validate_order_constit,
    validate_phase,
    validate_prefilt,
    validate_rayleigh_min,
    validate_robust_kw,
    validate_shallow,
    validate_solver,
    validate_trend,
    validate_verbose,
    validate_white,
)
from ._time_conversion import _epoch_offset, _normalize_time
from .confidence import (
    _confidence,
    _confidence_one_series,
    _mask_groups,
    _numpy_inv_gram,
    batch_gappy_linear_confidence,
    batch_linear_confidence,
    batch_mc_confidence,
)
from .constituent_selection import ut_cnstitsel
from .diagnostics import _PE, _SNR, ut_diagn, ut_rundescr, ut_rundescr_many
from .ellipse_params import ut_cs2cep
from .robustfit import robustfit
from .utilities import Bunch

# LRU cache of built bases (see solve_many._build_basis). Keyed by everything
# that determines the basis: time base, constituents, nodal/phase flags,
# band latitude, backend and precision. Byte-budgeted so huge ``auto``
# constituent sets cannot accumulate unbounded host/VRAM usage.
_BASIS_CACHE = OrderedDict()
_BASIS_CACHE_MAX_BYTES = 512 << 20
_ONES1 = np.ones(1, dtype=np.float64)
_PREFILT_EMPTY = []
_process_opts_last = (None, None)
_SLVINIT_DEFAULTS = {
    "conf_int": True,
    "cnstit": "auto",
    "notrend": 0,
    "prefilt": _PREFILT_EMPTY,
    "nodsatlint": 0,
    "nodsatnone": 0,
    "gwchlint": 0,
    "gwchnone": 0,
    "infer": None,
    "inferaprx": 0,
    "rmin": 1,
    "method": "ols",
    "tunrdn": 1,
    "linci": False,
    "white": 0,
    "nrlzn": 200,
    "lsfrqosmp": 1,
    "nodiagn": 0,
    "diagnplots": 0,
    "diagnminsnr": 2,
    "ordercnstit": None,
    "runtimedisp": "yyy",
}


def _basis_cache_get(key):
    B = _BASIS_CACHE.get(key)
    if B is not None:
        _BASIS_CACHE.move_to_end(key)
    return B


def _basis_cache_put(key, B):
    _BASIS_CACHE[key] = B
    _BASIS_CACHE.move_to_end(key)
    sizes = {k: int(v.dtype.itemsize * v.size) for k, v in _BASIS_CACHE.items()}
    total = sum(sizes.values())
    for k, s in list(sizes.items()):  # single oversized entry: never cache
        if s > _BASIS_CACHE_MAX_BYTES:
            del _BASIS_CACHE[k]
            total -= s
    for k, s in list(sizes.items()):  # evict oldest until within budget
        if total <= _BASIS_CACHE_MAX_BYTES:
            break
        if k in _BASIS_CACHE:
            del _BASIS_CACHE[k]
            total -= s


def _device_gram_xmod(xp, B, M_cols, twodim, W=None):
    """``xmod`` on device; Gram inverses via host ``numpy.linalg.inv``.

    CuPy ``inv`` can be exact 0 in the 2-D ``varXv``/``varYv`` combinations
    where NumPy leaves ~1e-19, which then disagrees with ``_confidence``.
    """
    M_d = xp.asarray(M_cols, dtype=B.dtype)
    xmod_d = B @ M_d
    if not twodim:
        xmod_d = xp.real(xmod_d)
    if W is None:
        bhb_m = B.conj().T @ B
        btb_m = B.T @ B
    else:
        w_col = xp.asarray(W, dtype=B.real.dtype).reshape(-1, 1)
        wb = w_col * B
        bhb_m = B.conj().T @ wb
        btb_m = B.T @ wb
    return {
        "xmod": xmod_d,
        "bhb_inv": _numpy_inv_gram(bhb_m),
        "btb_inv": _numpy_inv_gram(btb_m),
    }


def _device_linear_ci_host(xp, asnumpy, B, M_cols, twodim, W=None):
    """Host arrays for MC/gappy CI without D2H of full B."""
    d = _device_gram_xmod(xp, B, M_cols, twodim, W=W)
    xmod_h = asnumpy(d["xmod"])
    if not twodim:
        xmod_h = xmod_h.astype(np.float64)
    elif xmod_h.dtype == np.complex64:
        xmod_h = xmod_h.astype(np.complex128)
    return {
        "xmod": xmod_h,
        "bhb_inv": np.asarray(d["bhb_inv"], dtype=np.complex128),
        "btb_inv": np.asarray(d["btb_inv"], dtype=np.complex128),
    }


def _device_xmod_host(xp, asnumpy, B, m, twodim):
    """Model fit on device; only ``xmod`` is transferred to the host."""
    m_d = xp.asarray(m, dtype=B.dtype)
    if m_d.ndim == 1:
        m_d = m_d.reshape(-1, 1)
    xmod_d = B @ m_d
    if not twodim:
        xmod_d = xp.real(xmod_d)
    xmod_h = asnumpy(xmod_d)
    if not twodim:
        return xmod_h.astype(np.float64).reshape(-1)
    if xmod_h.dtype == np.complex64:
        xmod_h = xmod_h.astype(np.complex128)
    return xmod_h.reshape(-1)


def _infer_etil_columns(
    xp,
    t,
    tref,
    cnstit,
    lat,
    ngflgs,
    prefilt,
    nt,
    nR,
    approximate,
    precision="double",
):
    """Reference infer columns ``etilp``, ``etilm`` shaped (nt, nR) on ``xp``."""

    dtype = xp.complex64 if precision == "single" else xp.complex128
    etilp = xp.empty((nt, nR), dtype=dtype)
    etilm = xp.empty((nt, nR), dtype=dtype)
    t_arr = xp.asarray(t)
    # Keyword-only: positional 8th on ut_E_xp is ``tab``, not prefilt.
    pf = prefilt if prefilt else None

    if not approximate:
        for k, ref in enumerate(cnstit.R):
            eref = ut_E_xp(
                xp,
                t_arr,
                tref,
                ref.frq,
                ref.lind,
                lat,
                ngflgs,
                precision=precision,
                prefilt=pf,
            )
            q = (
                ut_E_xp(
                    xp,
                    t_arr,
                    tref,
                    ref.I.frq,
                    ref.I.lind,
                    lat,
                    ngflgs,
                    precision=precision,
                    prefilt=pf,
                )
                / eref
            )
            rp = xp.asarray(ref.I.Rp)
            rm = xp.asarray(ref.I.Rm)
            qsum_p = (q * rp).sum(axis=1)
            etilp[:, k] = eref[:, 0] * (1 + qsum_p)
            qsum_m = (q * xp.conj(rm)).sum(axis=1)
            etilm[:, k] = eref[:, 0] * (1 + qsum_m)
    else:
        for k, ref in enumerate(cnstit.R):
            eref = ut_E_xp(
                xp,
                t_arr,
                tref,
                ref.frq,
                ref.lind,
                lat,
                ngflgs,
                precision=precision,
                prefilt=pf,
            )[:, 0]
            etilp[:, k] = eref
            etilm[:, k] = eref
    return etilp, etilm


default_opts = {
    "constit": "auto",
    "order_constit": None,
    "conf_int": "linear",
    "method": "ols",
    "trend": True,
    "phase": "Greenwich",
    "nodal": True,
    "infer": None,
    "shallow": None,
    "prefilt": None,
    "MC_n": 200,
    "Rayleigh_min": 1,
    "robust_kw": {"weight_function": "cauchy"},
    "white": False,
    "verbose": True,
    "epoch": None,
    "gpu": False,
    "gpu_precision": "double",
}


def _prefilt_cache_key(prefilt):
    if prefilt is None or prefilt == [] or prefilt == ():
        return None
    try:
        frq = tuple(float(x) for x in np.asarray(prefilt["frq"], dtype=float).ravel())
        P = np.asarray(prefilt["P"]).ravel()
        if np.iscomplexobj(P):
            p_t = tuple((float(z.real), float(z.imag)) for z in P)
        else:
            p_t = tuple(float(x) for x in P)
        rng = tuple(float(x) for x in np.asarray(prefilt["rng"], dtype=float).ravel())
        return (frq, p_t, rng)
    except (KeyError, TypeError, ValueError):
        return ("invalid", id(prefilt))


def _opts_cache_key(opts, is_2D):
    constit = opts.get("constit", "auto")
    if constit != "auto" and constit is not None:
        constit = tuple(constit)
    shallow = opts.get("shallow")
    if shallow is not None and shallow != () and shallow != []:
        shallow = tuple(str(n).strip() for n in shallow)
    else:
        shallow = None
    infer = opts.get("infer")
    infer_k = None if infer is None or infer == "none" else id(infer)
    rk = opts.get("robust_kw")
    if rk is None:
        rk_k = None
    else:
        try:
            rk_k = tuple(sorted(rk.items()))
        except (AttributeError, TypeError):
            rk_k = ("invalid", id(rk))
    return (
        bool(is_2D),
        constit,
        opts.get("order_constit"),
        opts.get("conf_int", "linear"),
        opts.get("method", "ols"),
        opts.get("trend", True),
        opts.get("phase", "Greenwich"),
        opts.get("nodal", True),
        infer_k,
        shallow,
        _prefilt_cache_key(opts.get("prefilt")),
        opts.get("MC_n", 200),
        opts.get("Rayleigh_min", 1),
        opts.get("white", False),
        opts.get("verbose", True),
        opts.get("epoch"),
        opts.get("gpu", False),
        opts.get("gpu_precision", "double"),
        rk_k,
    )


def _process_opts(opts, is_2D):
    global _process_opts_last
    key = _opts_cache_key(opts, is_2D)
    if _process_opts_last[0] == key:
        return _process_opts_last[1]
    newopts = Bunch(default_opts)
    newopts.update_values(strict=True, **opts)
    newopts.infer = validate_infer(newopts.infer, is_2D)
    newopts.shallow = validate_shallow(newopts.shallow)
    newopts.prefilt = validate_prefilt(newopts.prefilt)
    newopts.MC_n = validate_mc_n(newopts.MC_n)
    newopts.method = validate_method(newopts.method)
    newopts.conf_int = validate_conf_int(newopts.conf_int)
    newopts.nodal = validate_nodal(newopts.nodal)
    newopts.phase = validate_phase(newopts.phase)
    newopts.white = validate_white(newopts.white)
    newopts.trend = validate_trend(newopts.trend)
    newopts.gpu = validate_gpu(newopts.gpu)
    newopts.constit = validate_constit(newopts.constit)
    newopts.Rayleigh_min = validate_rayleigh_min(newopts.Rayleigh_min)
    newopts.epoch = validate_epoch(newopts.epoch)
    newopts.gpu_precision = validate_gpu_precision(newopts.gpu_precision)
    newopts.verbose = validate_verbose(newopts.verbose)
    newopts.robust_kw = validate_robust_kw(newopts.robust_kw)
    snr = newopts.conf_int != "none"
    newopts.order_constit = validate_order_constit(newopts.order_constit, snr)

    compat_opts = _translate_opts(newopts)
    _process_opts_last = (key, compat_opts)
    return compat_opts


def _translate_opts(opts):
    # Temporary shim between new-style options and Matlab heritage.
    oldopts = Bunch()
    oldopts.cnstit = opts.constit
    oldopts.ordercnstit = opts.order_constit
    oldopts.infer = opts.infer  # we will not use the matlab names, though

    oldopts.conf_int = True
    if opts.conf_int == "linear":
        oldopts.linci = True
    elif opts.conf_int == "MC":
        oldopts.linci = False
    else:
        oldopts.conf_int = False
        oldopts.nodiagn = 1

    oldopts.notrend = not opts.trend
    oldopts["nodsatlint"] = False
    oldopts["nodsatnone"] = False
    oldopts["gwchlint"] = False
    oldopts["gwchnone"] = False
    if opts.nodal == "linear_time":
        oldopts["nodsatlint"] = True
    elif not opts.nodal:
        oldopts["nodsatnone"] = True
    if opts.phase == "linear_time":
        oldopts["gwchlint"] = True
    elif opts.phase == "raw":
        oldopts["gwchnone"] = True
    # Otherwise it should be default, 'Greenwich.'
    oldopts.rmin = opts.Rayleigh_min
    oldopts.white = opts.white
    oldopts.nrlzn = opts.MC_n
    oldopts.prefilt = opts.prefilt if opts.prefilt is not None else _PREFILT_EMPTY
    oldopts.newopts = opts  # So we can access new opts via the single "opt."
    oldopts["RunTimeDisp"] = opts.verbose
    oldopts.epoch = opts.epoch
    return oldopts


def solve(t, u, v=None, lat=None, **opts):
    """
    Calculate amplitude, phase, confidence intervals of tidal constituents.

    Parameters
    ----------
    t : array_like
        Time in days since `epoch`, or np.datetime64 array, or pandas datetime array.
    u : array_like
        Sea-surface height, velocity component, etc.
    v : {None, array_like}, optional
        If `u` is a velocity component, `v` is the orthogonal component.
    lat : float, required
        Latitude in degrees.
    epoch : {string, `datetime.date`, `datetime.datetime`}, if datenum is provided in t.
        Default `None` if `t` is `datetime`, `np.datetime64`, or `pd.datetime array.`
        Optional valid strings are
            - 'python' : if `t` is days since '0000-12-31'
            - 'matlab' : if `t` is days since '0000-00-00'
        Or, an arbitrary date in the form 'YYYY-MM-DD'.
    constit : {'auto', sequence}, optional
        List of strings with standard letter abbreviations of
        tidal constituents; or 'auto' to let the list be determined
        based on the time span.
    shallow : {None, sequence of str}, optional
        After automatic Rayleigh selection (for ``constit='auto'``) or when
        using an explicit constituent list, append these named shallow-water
        overtides or compound tides (e.g. ``('M4', 'MS4', 'M6')``). Names
        already present in the selected set are not duplicated. Unknown names
        raise ``ValueError``.
    conf_int : {'linear', 'MC', 'none'}, optional
        If not 'none' (string), calculate linearized confidence
        intervals, or use a Monte-Carlo simulation.
    method : {'ols', 'robust'}, optional
        Solve with ordinary least squares, or with a robust algorithm.
    trend : bool, optional
        True (default) to include a linear trend in the model.
    phase : {'Greenwich', 'linear_time', 'raw'}, optional
        Give Greenwich-referenced phase lags, an approximation
        using linearized times, or raw lags.
    nodal : {True, False, 'linear_time'}, optional
        True (default) to include nodal/satellite corrections;
        'linear_time' to use the linearized time approximation;
        False to omit nodal corrections.

    Returns
    -------
    coef : Bunch
        Data container with all configuration and solution information:

    Other Parameters
    ----------------
    infer : {None, dict or Bunch}, optional; default is None.
        If not None, the items are:

        **inferred_names** : {sequence of N strings}
            inferred constituent names
        **reference_names** : {sequence of N strings}
            reference constituent names
        **amp_ratios** : {sequence, N or 2N floats}
            amplitude ratios (unitless)
        **phase_offsets** : {sequence, N or 2N floats}
            phase offsets (degrees)
        **approximate** : {bool, optional (default is False)}
            use approximate method

        amp_ratios and phase_offsets have length N for a scalar
        time series, or 2N for a vector series.

    order_constit : {'PE', 'SNR', 'frequency', sequence}, optional
        The default is 'PE' (percent energy) order, returning results ordered from
        high energy to low.
        The 'SNR' order is from high signal-to-noise ratio to low, and is
        available only if `conf_int` is not 'none'. The
        'frequency' order is from low to high frequency. Alternatively, a
        sequence of constituent names may be supplied, typically the same list as
        given in the *constit* option.
    MC_n : integer, optional
        Number of Monte Carlo realizations when ``conf_int`` is ``'MC'``.
        Default is 200.
    robust_kw : dict, optional
        Keyword arguments for `robustfit`, if `method` is 'robust'.
    Rayleigh_min : float
        Minimum conventional Rayleigh criterion for automatic
        constituent selection; default is 1.
    white : bool
        If False (default), use band-averaged spectra from the
        residuals in the confidence limit estimates; if True,
        assume a white background spectrum.
    prefilt : {None, mapping}, optional
        MATLAB UTide ``PreFilt`` correction for filtering applied to the
        raw series before analysis. Mapping keys: ``P`` (transfer at
        ``frq``), ``frq`` (cph), ``rng`` ([min, max] acceptable ``|P|``).
        Interpolated onto constituent frequencies inside ``ut_E``; out-of-
        range or non-finite samples become 1. Default None (no correction).
    verbose : {True, False}, optional
        True (default) turns on verbose output. False emits no messages.
    gpu : {False, True}, optional
        If True, run basis construction and (for ``method='ols'``) the
        least-squares solve on the GPU via CuPy, returning results on the
        host. Requires CuPy with a working CUDA device. If the requested
        nodal/phase flags have no GPU basis, :func:`warn_gpu_fallback` is
        emitted and NumPy is used. Default is False.
    gpu_precision : {'double', 'single'}, optional
        Precision of the GPU computation. 'double' (default) matches the CPU
        result to round-off. 'single' runs the harmonic basis and the solve
        in float32 (the astronomical-argument reduction stays float64 for
        phase accuracy) for a large speedup on consumer GPUs whose FP64
        throughput is throttled, at reduced precision -- typically 3-5
        significant digits in amplitude, ~0.005 deg in phase, and worse for
        large batches or ill-conditioned fits. Use it for screening, not for
        final-precision results. Ignored when ``gpu`` is False.

    Note
    ----
    `utide.reconstruct` requires the calculation of confidence intervals.

    Notes
    -----

    To be added: much additional explanation.

    There will also be more "Other Parameters".

    """

    compat_opts = _process_opts(opts, v is not None)
    coef = _solv1(t, u, v, lat, **compat_opts)

    return coef


def solve_many(
    t,
    u,
    v=None,
    lat=None,
    gpu=True,
    epoch=None,
    constit="auto",
    trend=True,
    nodal=True,
    phase="Greenwich",
    Rayleigh_min=1,
    verbose=True,
    gpu_precision="double",
    chunk_size=None,
    solver="lstsq",
    gappy="auto",
    lat_bin=2.0,
    shallow=None,
    infer=None,
    conf_int="none",
    MC_n=200,
    white=False,
    method="ols",
    robust_kw=None,
    order_constit=None,
    prefilt=None,
):
    """
    Vectorized OLS (or robust IRLS) tidal fit for many series sharing one time base.

    Batch counterpart to :func:`solve`. Given ``S`` series sampled at the
    same times ``t``, it builds the harmonic model **once** and solves all
    series in a single (optionally GPU) least-squares call -- far faster than
    looping :func:`solve` over each series. Returns amplitudes and Greenwich
    phases per constituent per series.

    ``method='robust'`` runs IRLS per series on the shared basis (CPU or GPU).
    Batched **linear** or **Monte Carlo** confidence intervals are
    available via ``conf_int='linear'`` or ``conf_int='MC'`` (host MC).

    Parameters
    ----------
    t : array_like (nt,)
        Times shared by every series (days since ``epoch``, or datetime-like).
    u : array_like (nt,) or (nt, S)
        One or more scalar series (columns are series).
    v : array_like, optional
        Orthogonal component(s), same shape as ``u``, for a 2-D (u, v) fit.
    lat : float or array_like
        Latitude in degrees (required). A scalar applies one nodal correction
        to the whole batch; an array (one value per series) groups the series
        into latitude bands (see ``lat_bin``) so geographically spread series
        each get an appropriate nodal correction.
    gpu : bool, optional
        Use the CuPy backend (default True). Requires CuPy with a working CUDA
        device; raises ``RuntimeError`` via :func:`get_xp` if CuPy/CUDA is
        unavailable (no silent CPU fallback). If nodal/phase flags have no GPU
        basis, :func:`warn_gpu_fallback` is emitted and NumPy is used.
    epoch, constit, trend, nodal, phase, Rayleigh_min, verbose, shallow
        As in :func:`solve`.
    infer : {None, dict or Bunch}, optional
        Constituent inference (reference/inferred coupling), as in :func:`solve`.
    method : {'ols', 'robust'}, optional
        Ordinary least squares (default) or per-series robust IRLS on the
        shared basis, as in :func:`solve`.
    robust_kw : dict, optional
        Keyword arguments for :func:`robustfit` when ``method`` is ``'robust'``.
        Default ``{'weight_function': 'cauchy'}``.
    order_constit : {'PE', 'SNR', 'frequency', sequence}, optional
        Shared constituent order for the batch (one name vector). Default
        ``PE`` ranks by total energy summed over series. ``SNR`` needs
        ``conf_int`` other than ``'none'``.
    gpu_precision : {'double', 'single'}, optional
        Precision of the batched GPU solve; 'single' is much faster on
        consumer GPUs at reduced precision. As in :func:`solve`.
    chunk_size : int or None, optional
        Maximum number of series solved per device call. ``None`` (default)
        picks a size from free GPU memory so very large ``S`` (or long
        records) does not exhaust VRAM; the model matrix stays resident while
        series stream through. Ignored on the CPU.
    solver : {'lstsq', 'normal'}, optional
        CPU: 'lstsq' (default) is QR least-squares; 'normal' uses Gram
        ``G = B^H B`` (Cholesky-gated, QR fallback). GPU complete
        (non-gappy) OLS always uses that Gram path in double precision
        (same as gappy ``ne``): QR on ``(nt × nm)`` is the stall; ``nm×nm``
        solve matches QR ``A`` to ~1e-10 for standard 8 tides + trend.
        GPU single precision still uses ``lstsq``. Ill-conditioned Gram
        falls back to QR.
    gappy : {'auto', 'group', 'ne'}, optional
        How gappy series (per-series NaN gaps) are solved. 'group' (the
        historical path) groups series that share an identical valid-sample
        pattern and solves each group with one factorization -- fast when
        many series share gaps, but degenerates to one solve per series when
        every series has its own gap pattern. 'ne' builds one (nm x nm)
        masked normal-equation system per series from the shared basis and
        solves them all in a single batched call, independent of gap
        patterns; the added conditioning of the Gram matrix is gated by a
        per-series fallback to the grouped path. 'auto' (default) uses 'ne'
        only when a latitude band has more than 8 distinct gap patterns,
        where grouping stops amortizing. Series below the sample floor are
        returned as NaN under both methods.
    lat_bin : float, optional
        Latitude-band width in degrees used when ``lat`` is an array; series
        within a band share one basis. Default 2.0 (the nodal correction varies
        little over a couple of degrees).
    conf_int : {'none', 'linear', 'MC'}, optional
        ``'none'`` (default) skips confidence intervals. ``'linear'`` or ``'MC'``
        add ``A_ci`` / ``g_ci`` (and 2-D ellipse CI fields) per series for
        :func:`utide.reconstruct_many` ``min_SNR``. Gappy series use row-masked
        estimates where supported.
    MC_n : int, optional
        Monte Carlo draw count when ``conf_int='MC'`` (default 200).
    white : bool, optional
        If False (default), band-averaged residual spectra enter linear (and MC)
        confidence limits; if True, assume a white background spectrum, as in
        :func:`solve`.
    prefilt : {None, mapping}, optional
        MATLAB UTide ``PreFilt`` (``P``, ``frq``, ``rng``), as in :func:`solve`.

    Returns
    -------
    out : `Bunch`
        ``name`` (nc,), ``frq`` (nc,), and per-series results shaped ``(nc, S)``:
        ``A`` and ``g`` for scalar input, or ``Lsmaj``, ``Lsmin``, ``theta``,
        ``g`` for (u, v) input. Also ``mean`` (S,) [or ``umean``/``vmean``],
        and ``slope`` (S,) [or ``uslope``/``vslope``] when ``trend`` is True.

    Notes
    -----
    Per-series gaps are supported: depending on ``gappy`` the gappy series are
    either grouped by their valid-sample pattern (one factorization per
    pattern) or solved through batched masked normal equations (one small
    system per series, no grouping). No-gap data always takes the single
    fast batched path. All series share the constituent set selected from
    the full time base. Series that are entirely NaN, or that have fewer
    valid samples than model parameters, are returned as NaN. Rows where
    ``t`` itself is NaN are dropped for all series.

    The basis depends only on the time base, constituents, nodal/phase
    flags, band latitude, backend and precision; it is cached (LRU, byte
    budgeted) so repeated ``solve_many`` calls with the same time base skip
    the rebuild, which typically dominates runtime.

    """
    if lat is None:
        raise ValueError("Latitude must be supplied")
    conf_int = validate_conf_int(conf_int)
    method = validate_method(method)
    MC_n = validate_mc_n(MC_n)
    shallow = validate_shallow(shallow)
    order_constit = validate_order_constit(order_constit, conf_int != "none")
    nodal = validate_nodal(nodal)
    phase = validate_phase(phase)
    white = validate_white(white)
    trend = validate_trend(trend)
    gpu = validate_gpu(gpu)
    constit = validate_constit(constit)
    Rayleigh_min = validate_rayleigh_min(Rayleigh_min)
    epoch = validate_epoch(epoch)
    gappy = validate_gappy(gappy)
    gpu_precision = validate_gpu_precision(gpu_precision)
    verbose = validate_verbose(verbose)
    solver = validate_solver(solver)
    lat_bin = validate_lat_bin(lat_bin)
    chunk_size = validate_chunk_size(chunk_size)
    robust_kw = validate_robust_kw(robust_kw)
    prefilt = validate_prefilt(prefilt)

    t = _normalize_time(np.atleast_1d(t), epoch).astype(float)
    twodim = v is not None
    infer = validate_infer(infer, twodim)
    u = np.atleast_1d(u)
    U = u[:, np.newaxis] if u.ndim == 1 else u
    if twodim:
        v = np.atleast_1d(v)
        V = v[:, np.newaxis] if v.ndim == 1 else v
        X = U + 1j * V
    else:
        X = U.astype(float)

    # Drop rows where the (shared) time is invalid.
    tfin = np.isfinite(t)
    t = t[tfin]
    X = X[tfin]
    nt, S = X.shape
    tin = t.copy()

    lor = np.ptp(t)
    tref = 0.5 * (t[0] + t[-1])

    # Translate the nodal/phase flags to ngflgs (mirrors _translate_opts).
    ngflgs = [
        nodal == "linear_time",
        not nodal,
        phase == "linear_time",
        phase == "raw",
    ]

    cnstit, coef = ut_cnstitsel(
        tref,
        Rayleigh_min / (24 * lor),
        constit,
        infer,
        shallow=shallow,
    )
    nNR = coef.nNR
    nR = coef.nR
    nI = coef.nI
    nm = 2 * nNR + 2 * nR + 1 + (1 if trend else 0)

    eps = np.finfo(np.float64).eps
    equi = bool(np.var(np.unique(np.diff(tin))) < eps)
    elor = lor * nt / (nt - 1)
    ci_base_kw = {
        "tin": tin,
        "t": t,
        "elor": elor,
        "frq": coef.aux.frq,
        "equi": equi,
        "white": bool(white),
        "lsfrqosmp": 1,
    }

    want_gpu = bool(gpu)
    xp, use_gpu = get_xp_for_ngflgs(
        want_gpu,
        ngflgs,
        f"ngflgs={list(ngflgs)} has no GPU basis implementation",
    )
    do_ci = conf_int in ("linear", "MC")
    do_mc = conf_int == "MC"
    gpu_single = use_gpu and gpu_precision == "single"
    gappy_mode = gappy
    ne_used = False

    # Latitude: a scalar (one nodal correction for the whole batch) or one value
    # per series. With per-series latitudes the stations are grouped into bands
    # of width ``lat_bin`` degrees (the nodal correction varies slowly and
    # weakly with latitude) and a basis is built once per band.
    if np.ndim(lat) == 0:
        lat_arr = np.full(S, float(lat))
    else:
        lat_arr = np.asarray(lat, dtype=float)
        if lat_arr.shape != (S,):
            raise ValueError("lat must be a scalar or one value per series")

    infer_sig = None
    if infer is not None:
        infer_sig = (
            tuple(infer.inferred_names),
            tuple(infer.reference_names),
            tuple(float(x) for x in infer.amp_ratios),
            tuple(float(x) for x in infer.phase_offsets),
            bool(infer.approximate),
        )

    prefilt_sig = _prefilt_cache_key(prefilt)
    _basis_sig = (
        hashlib.md5(np.ascontiguousarray(t, dtype="<f8").tobytes()).hexdigest(),
        float(tref),
        bool(trend),
        tuple(int(f) for f in ngflgs),
        bool(gpu_single),
        bool(use_gpu),
        tuple(np.asarray(cnstit.NR.frq, dtype=float).tolist()),
        tuple(np.asarray(cnstit.NR.lind, dtype=int).tolist()),
        infer_sig,
        nR,
        prefilt_sig,
    )

    def _build_basis(blat):
        key = (_basis_sig, round(float(blat), 6))
        cached = _basis_cache_get(key)
        if cached is not None:
            return cached
        E = ut_E_xp(
            xp,
            xp.asarray(t),
            tref,
            cnstit.NR.frq,
            cnstit.NR.lind,
            blat,
            ngflgs,
            precision="single" if gpu_single else "double",
            prefilt=prefilt,
        )
        etilp = etilm = None
        if infer is not None:
            etilp, etilm = _infer_etil_columns(
                xp,
                t,
                tref,
                cnstit,
                blat,
                ngflgs,
                prefilt if prefilt is not None else [],
                nt,
                nR,
                infer.approximate,
                "single" if gpu_single else "double",
            )
        trend_col = None if not trend else xp.asarray((t - tref) / lor)
        B = _pack_harmonic_basis(
            xp,
            E,
            trend_col,
            include_mean=True,
            etilp=etilp,
            etilm=etilm,
        )
        _basis_cache_put(key, B)
        return B

    def _auto_chunk(B, nrows):
        # Columns per solve, bounded so X-on-device + lstsq workspace fit VRAM.
        if not use_gpu:
            return 1 << 30  # host RAM: no chunking needed
        free, _total = xp.cuda.runtime.memGetInfo()
        per_col = nrows * B.dtype.itemsize * 4  # X + workspace headroom
        budget = max(int(free * 0.25), 64 << 20)
        return max(1, budget // per_col)

    def _solve_group(B, rows, cols):
        Bg = B if rows.all() else B[xp.asarray(np.flatnonzero(rows))]
        cc = chunk_size or _auto_chunk(B, Bg.shape[0])
        # Gram NE once per group (shared across column chunks). GPU complete
        # OLS uses NE in double precision even when solver='lstsq' so the
        # tall-skinny QR is not the stall; CPU still defaults to lstsq.
        use_normal = (use_gpu or solver != "lstsq") and not gpu_single
        G = BgH = None
        if use_normal:
            G = Bg.conj().T @ Bg
            try:
                xp.linalg.cholesky(G)
            except Exception:  # noqa: BLE001  (LinAlgError, backend-dependent)
                use_normal = False
            else:
                BgH = Bg.conj().T
        parts = []
        for i in range(0, len(cols), cc):
            Xg = xp.asarray(X[np.ix_(rows, cols[i : i + cc])], dtype=B.dtype)
            if use_normal:
                Mg = xp.linalg.solve(G, BgH @ Xg)
            else:
                Mg = _complete_ols(xp, Bg, Xg, use_ne=False)
            parts.append(asnumpy(Mg))
        Mg = parts[0] if len(parts) == 1 else np.concatenate(parts, axis=1)
        return Mg.astype(np.complex128) if Mg.dtype == np.complex64 else Mg

    def _solve_gappy_ne(B, gappy_cols):
        # Masked batched normal equations: one (nm x nm) system per series,
        # accumulated from the shared basis -- no grouping by gap pattern, so
        # series with distinct gaps are still solved in batch. N_s =
        # sum_t mask[t, s] * conj(b_t) b_t^T, rhs_s = B^H x_s (masked to 0).
        cols_all = np.asarray(gappy_cols)
        nvalid = present[:, cols_all].sum(axis=0)
        keep = cols_all[nvalid > nm]
        dropped = int(len(cols_all) - len(keep))
        if keep.size == 0:
            return 0, dropped
        if use_gpu:
            free, _total = xp.cuda.runtime.memGetInfo()
            per_series = nm * nm * B.dtype.itemsize * 4  # N + solve workspace
            budget = int(free * 0.25) if chunk_size is None else (1 << 62)
            scc = min(len(keep), max(1, budget // per_series))
        else:
            scc = len(keep)
        tchunk = max(1024, int(96e6 // (nm * nm * B.dtype.itemsize)))
        for i0 in range(0, len(keep), scc):
            cols = keep[i0 : i0 + scc]
            Pc = present[:, cols]
            Wt = xp.asarray(Pc.astype(B.real.dtype)).T.astype(B.dtype)  # (Scc, nt)
            Xz = xp.asarray(np.where(Pc, X[:, cols], 0), dtype=B.dtype)
            rhs = B.conj().T @ Xz  # (nm, Scc)
            N = xp.zeros((len(cols), nm, nm), dtype=B.dtype)
            for i in range(0, nt, tchunk):
                Bc = B[i : i + tchunk]
                outer = Bc[:, :, None].conj() * Bc[:, None, :]  # (tc, nm, nm)
                N += (Wt[:, i : i + tchunk] @ outer.reshape(-1, nm * nm)).reshape(
                    len(cols),
                    nm,
                    nm,
                )
            try:
                sol = xp.linalg.solve(N, xp.swapaxes(rhs, 0, 1)[:, :, None])
                M[:, cols] = asnumpy(sol[:, :, 0].T).astype(np.complex128)
            except Exception:
                # Rank-deficient / singular Gram system: fall back per series
                # to the grouped-path solver (lstsq, minimum-norm), which is
                # also what the historical path does for such designs.
                for col in cols:
                    rows = present[:, col]
                    try:
                        M[:, col] = _solve_group(B, rows, np.asarray([col]))[:, 0]
                    except Exception:  # noqa: BLE001
                        pass  # leave NaN
        return 1, dropped

    def _solve_robust_block(B, block_cols):
        dropped = 0
        ng = 0
        for col in np.asarray(block_cols):
            rows = present[:, col]
            nval = int(rows.sum())
            if nval <= nm:
                dropped += 1
                continue
            if rows.all():
                Bg = B
            else:
                Bg = B[xp.asarray(np.flatnonzero(rows))]
            yg = xp.asarray(X[rows, col], dtype=B.dtype)
            rf = robustfit(Bg, yg, **robust_kw)
            M[:, col] = asnumpy(rf.b)
            weights[rows, col] = np.asarray(asnumpy(rf.w), dtype=np.float64).reshape(-1)
            ng += 1
        return ng, dropped

    def _solve_block(B, block_cols):
        # Within one basis (latitude band): no-gap columns take the batched
        # fast path; gappy columns are either grouped by valid-sample pattern
        # or solved with masked batched normal equations (see ``gappy``).
        nonlocal ne_used
        if method == "robust":
            return _solve_robust_block(B, block_cols)
        ng = dropped = 0
        colok = present[:, block_cols].all(axis=0)
        cf = block_cols[colok]
        if cf.size:
            M[:, cf] = _solve_group(B, np.ones(nt, dtype=bool), cf)
            ng += 1
        gappy = block_cols[~colok]
        if gappy.size:
            if gappy_mode == "ne":
                use_ne = True
            else:
                keys = np.packbits(present[:, gappy], axis=0).T
                use_ne = gappy_mode == "auto" and len({k.tobytes() for k in keys}) > 8
            if use_ne:
                ne_used = True
                ng_ne, dropped = _solve_gappy_ne(B, gappy)
                ng += ng_ne
            else:
                groups = {}
                for j, col in enumerate(gappy):
                    if not present[:, col].any():
                        dropped += 1
                        continue
                    groups.setdefault(keys[j].tobytes(), []).append(col)
                for gcols in groups.values():
                    rows = present[:, gcols[0]]
                    if int(rows.sum()) <= nm:
                        dropped += len(gcols)
                        continue
                    M[:, np.asarray(gcols)] = _solve_group(B, rows, np.asarray(gcols))
                    ng += 1
        return ng, dropped

    M = np.full((nm, S), np.nan, dtype=np.complex128)
    present = np.isfinite(X)
    weights = np.zeros((nt, S), dtype=np.float64) if method == "robust" else None
    infer_ci = infer is not None
    n_ci = (nNR + nR + nI) if infer_ci else nNR
    ci_series_kw = {
        **ci_base_kw,
        "cnstit": cnstit,
        "nNR": nNR,
        "present": present,
        "nm": nm,
        "infer": infer_ci,
    }
    ci_mc_kw = {**ci_series_kw, "nrlzn": MC_n}
    if np.ndim(lat) == 0:
        bands = {0: np.arange(S)}
    else:
        key = np.round(lat_arr / lat_bin).astype(int)
        bands = {}
        for s in range(S):
            bands.setdefault(int(key[s]), []).append(s)
        bands = {k: np.asarray(v) for k, v in bands.items()}

    def _basis_on_host(B):
        b = asnumpy(B)
        if b.dtype == np.complex64:
            b = b.astype(np.complex128)
        return b

    ngroups = n_dropped = 0
    for bcols in bands.values():
        bcols = np.asarray(bcols)
        B = _build_basis(float(np.mean(lat_arr[bcols])))
        ng, ndrop = _solve_block(B, bcols)
        ngroups += ng
        n_dropped += ndrop

    if verbose:
        where = "gpu" if use_gpu else "cpu"
        bandmsg = f", {len(bands)} lat bands" if len(bands) > 1 else ""
        drop = f", {n_dropped} series too gappy (NaN)" if n_dropped else ""
        gapmsg = " [masked-NE]" if ne_used else ""
        print(
            f"solve_many: {S} series, {nNR} constituents, {nt} times [{where}]{bandmsg}{drop}{gapmsg} ...",
        )

    ap, am = ap_am_from_m(np, M, nNR, nR)
    Xu, Yu, Xv, Yv = xy_from_ap_am(np, ap, am, twodim)

    if do_ci and method == "robust":
        if twodim:
            ci_lsmaj = np.full((n_ci, S), np.nan)
            ci_lsmin = np.full((n_ci, S), np.nan)
            ci_theta = np.full((n_ci, S), np.nan)
            ci_g = np.full((n_ci, S), np.nan)
        else:
            ci_a = np.full((n_ci, S), np.nan)
            ci_g = np.full((n_ci, S), np.nan)

        def _assign_robust_ci(s, coef):
            if twodim:
                ci_lsmaj[:, s] = coef.Lsmaj_ci
                ci_lsmin[:, s] = coef.Lsmin_ci
                ci_theta[:, s] = coef.theta_ci
                ci_g[:, s] = coef.g_ci
            else:
                ci_a[:, s] = coef.A_ci
                ci_g[:, s] = coef.g_ci

        for bcols in bands.values():
            bcols = np.asarray(bcols)
            B = _build_basis(float(np.mean(lat_arr[bcols])))
            B_host = _basis_on_host(B)
            for s in bcols:
                rows = present[:, s]
                if int(rows.sum()) <= nm or not np.isfinite(M[0, s]):
                    continue
                B_s = B_host if rows.all() else B_host[rows]
                xraw = X[rows, s]
                if not twodim:
                    xraw = np.asarray(xraw, dtype=float)
                packed = _confidence_one_series(
                    B_s,
                    M[:, s],
                    xraw,
                    Xu[:, s],
                    Yu[:, s],
                    [] if Xv is None else Xv[:, s],
                    [] if Yv is None else Yv[:, s],
                    cnstit,
                    nNR,
                    coef.aux.frq,
                    tin_s=tin[rows],
                    t_s=t[rows],
                    elor=elor,
                    equi=equi,
                    white=bool(white),
                    lsfrqosmp=1,
                    nrlzn=MC_n,
                    twodim=twodim,
                    infer=infer_ci,
                    linci=conf_int == "linear",
                    W=weights[rows, s],
                )
                _assign_robust_ci(s, packed)
        do_ci_ols = False
    else:
        do_ci_ols = do_ci

    if do_ci_ols:
        if twodim:
            ci_lsmaj = np.full((n_ci, S), np.nan)
            ci_lsmin = np.full((n_ci, S), np.nan)
            ci_theta = np.full((n_ci, S), np.nan)
            ci_g = np.full((n_ci, S), np.nan)
        else:
            ci_a = np.full((n_ci, S), np.nan)
            ci_g = np.full((n_ci, S), np.nan)

        def _assign_ci(sub, packed):
            if twodim:
                ci_lsmaj[:, sub] = packed[0]
                ci_lsmin[:, sub] = packed[1]
                ci_theta[:, sub] = packed[2]
                ci_g[:, sub] = packed[3]
            else:
                ci_a[:, sub] = packed[0]
                ci_g[:, sub] = packed[1]

        def _linear_complete(sub, B):
            sub = np.asarray(sub)
            if use_gpu:
                # Host numpy inv of the device Gram + host CI formula (same
                # varMSM / Gamma_P / varXv as ``_confidence``).
                ci_extra = _device_linear_ci_host(xp, asnumpy, B, M[:, sub], twodim)
                if infer_ci:
                    kw = {**ci_series_kw, "cols": sub, "twodim": twodim, "nrlzn": MC_n}
                    return batch_gappy_linear_confidence(
                        None,
                        M,
                        X,
                        Xu,
                        Yu,
                        Xv,
                        Yv,
                        bhb_inv_full=ci_extra["bhb_inv"],
                        btb_inv_full=ci_extra["btb_inv"],
                        xmod=ci_extra["xmod"],
                        basis_mask=np.ones(X.shape[0], dtype=bool),
                        **kw,
                    )
                xsub = X[:, sub] if twodim else X[:, sub].astype(float)
                return batch_linear_confidence(
                    None,
                    M[:, sub],
                    xsub,
                    Xu[:, sub],
                    Yu[:, sub],
                    None if not twodim else Xv[:, sub],
                    None if not twodim else Yv[:, sub],
                    twodim,
                    **ci_base_kw,
                    **ci_extra,
                )
            if infer_ci:
                kw = {**ci_series_kw, "cols": sub, "twodim": twodim, "nrlzn": MC_n}
                return batch_gappy_linear_confidence(
                    _basis_on_host(B),
                    M,
                    X,
                    Xu,
                    Yu,
                    Xv,
                    Yv,
                    **kw,
                )
            if twodim:
                return batch_linear_confidence(
                    _basis_on_host(B),
                    M[:, sub],
                    X[:, sub],
                    Xu[:, sub],
                    Yu[:, sub],
                    Xv[:, sub],
                    Yv[:, sub],
                    True,
                    **ci_base_kw,
                )
            return batch_linear_confidence(
                _basis_on_host(B),
                M[:, sub],
                X[:, sub].astype(float),
                Xu[:, sub],
                Yu[:, sub],
                None,
                None,
                False,
                **ci_base_kw,
            )

        def _mc_complete(sub, B):
            sub = np.asarray(sub)
            mc_kw = {**ci_mc_kw, "cols": sub, "twodim": twodim}
            if use_gpu:
                ci_extra = _device_linear_ci_host(xp, asnumpy, B, M[:, sub], twodim)
                return batch_mc_confidence(
                    None,
                    M,
                    X,
                    Xu,
                    Yu,
                    Xv,
                    Yv,
                    bhb_inv_full=ci_extra["bhb_inv"],
                    btb_inv_full=ci_extra["btb_inv"],
                    xmod=ci_extra["xmod"],
                    **mc_kw,
                )
            return batch_mc_confidence(
                _basis_on_host(B),
                M,
                X,
                Xu,
                Yu,
                Xv,
                Yv,
                **mc_kw,
            )

        def _process_gappy(sub, B):
            sub = np.asarray(sub)
            for scols in _mask_groups(sub, present).values():
                scols = np.asarray(scols)
                rows = present[:, scols[0]]
                if rows.all():
                    packed = (
                        _mc_complete(scols, B) if do_mc else _linear_complete(scols, B)
                    )
                    _assign_ci(scols, packed)
                    continue
                kw_series = (
                    {**ci_mc_kw, "cols": scols, "twodim": twodim}
                    if do_mc
                    else {**ci_series_kw, "cols": scols, "twodim": twodim}
                )
                if use_gpu:
                    rows_d = xp.asarray(rows)
                    B_g = B[rows_d]
                    ci_extra = _device_linear_ci_host(
                        xp,
                        asnumpy,
                        B_g,
                        M[:, scols],
                        twodim,
                    )
                    tin_r = tin[rows]
                    t_r = t[rows]
                    if do_mc:
                        packed = batch_mc_confidence(
                            None,
                            M,
                            X,
                            Xu,
                            Yu,
                            Xv,
                            Yv,
                            basis_mask=rows,
                            bhb_inv_full=ci_extra["bhb_inv"],
                            btb_inv_full=ci_extra["btb_inv"],
                            xmod=ci_extra["xmod"],
                            tin=tin_r,
                            t=t_r,
                            **kw_series,
                        )
                    elif infer_ci:
                        packed = batch_gappy_linear_confidence(
                            None,
                            M,
                            X,
                            Xu,
                            Yu,
                            Xv,
                            Yv,
                            basis_mask=rows,
                            bhb_inv_full=ci_extra["bhb_inv"],
                            btb_inv_full=ci_extra["btb_inv"],
                            xmod=ci_extra["xmod"],
                            tin=tin_r,
                            t=t_r,
                            nrlzn=MC_n,
                            **{
                                k: v
                                for k, v in kw_series.items()
                                if k not in ("tin", "t")
                            },
                        )
                    else:
                        kw_lin = {**ci_base_kw, "tin": tin_r, "t": t_r}
                        if twodim:
                            packed = batch_linear_confidence(
                                None,
                                M[:, scols],
                                X[np.ix_(rows, scols)],
                                Xu[:, scols],
                                Yu[:, scols],
                                Xv[:, scols],
                                Yv[:, scols],
                                True,
                                **kw_lin,
                                **ci_extra,
                            )
                        else:
                            packed = batch_linear_confidence(
                                None,
                                M[:, scols],
                                X[np.ix_(rows, scols)].astype(float),
                                Xu[:, scols],
                                Yu[:, scols],
                                None,
                                None,
                                False,
                                **kw_lin,
                                **ci_extra,
                            )
                    _assign_ci(scols, packed)
                    continue
                b_host = _basis_on_host(B)
                if do_mc:
                    packed = batch_mc_confidence(
                        b_host,
                        M,
                        X,
                        Xu,
                        Yu,
                        Xv,
                        Yv,
                        **kw_series,
                    )
                else:
                    packed = batch_gappy_linear_confidence(
                        b_host,
                        M,
                        X,
                        Xu,
                        Yu,
                        Xv,
                        Yv,
                        nrlzn=MC_n,
                        **kw_series,
                    )
                _assign_ci(scols, packed)

        for bcols in bands.values():
            bcols = np.asarray(bcols)
            B = _build_basis(float(np.mean(lat_arr[bcols])))

            valid = np.asarray(
                [s for s in bcols if int(present[:, s].sum()) > nm],
                dtype=int,
            )
            if not valid.size:
                continue

            full_ok = present[:, valid].all(axis=0)
            complete = valid[full_ok]
            gappy = valid[~full_ok]

            if complete.size:
                packed = (
                    _mc_complete(complete, B)
                    if do_mc
                    else _linear_complete(complete, B)
                )
                _assign_ci(complete, packed)

            if gappy.size:
                _process_gappy(gappy, B)

    out = Bunch(
        name=coef.name,
        frq=coef.aux.frq,
        lat=lat,
        nseries=S,
        aux=Bunch(
            lind=coef.aux.lind,
            frq=coef.aux.frq,
            reftime=tref,
            lat=float(np.median(lat_arr)),
            ngflgs=list(ngflgs),
            twodim=twodim,
            trend=trend,
            lor=lor,
        ),
    )
    if not twodim:
        A, _, _, g = ut_cs2cep(Xu, Yu)
        if infer is not None:
            ap_i, am_i = infer_coupled_ap_am(np, ap, am, cnstit, nNR)
            xu_i, yu_i, _, _ = xy_from_ap_am(np, ap_i, am_i, False)
            a_i, _, _, g_i = ut_cs2cep(xu_i, yu_i)
            A = np.vstack((A, a_i))
            g = np.vstack((g, g_i))
        out.A, out.g = A, g
        if do_ci:
            out.A_ci, out.g_ci = ci_a, ci_g
        if trend:
            out.mean = np.real(M[-2])
            out.slope = np.real(M[-1]) / lor
        else:
            out.mean = np.real(M[-1])
    else:
        Lsmaj, Lsmin, theta, g = ut_cs2cep(Xu, Yu, Xv, Yv)
        if infer is not None:
            ap_i, am_i = infer_coupled_ap_am(np, ap, am, cnstit, nNR)
            xu_i, yu_i, xv_i, yv_i = xy_from_ap_am(np, ap_i, am_i, True)
            ls_i = ut_cs2cep(xu_i, yu_i, xv_i, yv_i)
            Lsmaj = np.vstack((Lsmaj, ls_i[0]))
            Lsmin = np.vstack((Lsmin, ls_i[1]))
            theta = np.vstack((theta, ls_i[2]))
            g = np.vstack((g, ls_i[3]))
        out.Lsmaj, out.Lsmin, out.theta, out.g = Lsmaj, Lsmin, theta, g
        if do_ci:
            out.Lsmaj_ci, out.Lsmin_ci = ci_lsmaj, ci_lsmin
            out.theta_ci, out.g_ci = ci_theta, ci_g
        if trend:
            out.umean = np.real(M[-2])
            out.vmean = np.imag(M[-2])
            out.uslope = np.real(M[-1]) / lor
            out.vslope = np.imag(M[-1]) / lor
        else:
            out.umean = np.real(M[-1])
            out.vmean = np.imag(M[-1])

    if method == "robust":
        out.weights = weights
    _reorder_many(out, order_constit, twodim)
    if u.ndim == 1:
        # collapse singleton series axis for convenience
        for k in (
            "A",
            "g",
            "A_ci",
            "g_ci",
            "Lsmaj",
            "Lsmin",
            "theta",
            "Lsmaj_ci",
            "Lsmin_ci",
            "theta_ci",
        ):
            if k in out:
                out[k] = out[k][:, 0]
        if "weights" in out and out.weights.ndim == 2:
            out.weights = out.weights[:, 0]
    out.aux.rundescr = ut_rundescr_many(
        nseries=S,
        nNR=nNR,
        nt=nt,
        lor=lor,
        lat=float(np.median(lat_arr)),
        constit=constit,
        trend=trend,
        nodal=nodal,
        phase=phase,
        gpu=use_gpu,
        nR=nR,
        nI=nI,
        method=method,
        conf_int=conf_int,
        white=bool(white),
    )
    return out


def _solv1(tin, uin, vin, lat, **opts):
    # The following returns a possibly modified copy of tin (ndarray).
    # t, u, v are fully edited ndarrays (unless v is None).
    packed = _slvinit(tin, uin, vin, lat, **opts)
    tin, t, u, v, tref, lor, elor, opt = packed
    t_offset = float(opt.pop("_host_t_offset", 0.0) or 0.0)
    nt = len(t)
    if opt["RunTimeDisp"]:
        print("solve: ", end="")

    # opt['cnstit'] = cnstit
    cnstit, coef = ut_cnstitsel(
        tref,
        opt["rmin"] / (24 * lor),
        opt["cnstit"],
        opt["infer"],
        shallow=opt.newopts.shallow,
    )

    coef.aux.opt = opt
    coef.aux.lat = lat

    if opt["RunTimeDisp"]:
        print("matrix prep ... ", end="")

    ngflgs = [opt["nodsatlint"], opt["nodsatnone"], opt["gwchlint"], opt["gwchnone"]]

    # Select the array backend. The GPU path accelerates basis construction
    # and (for OLS) the least-squares solve; it is used only for the
    # configurations it supports, falling back to NumPy otherwise.
    want_gpu = bool(opt.newopts.gpu)
    xp, use_gpu = get_xp_for_ngflgs(
        want_gpu,
        ngflgs,
        f"ngflgs={list(ngflgs)} has no GPU basis implementation",
    )
    if want_gpu and not use_gpu and opt["RunTimeDisp"]:
        print("(gpu unsupported for these options; using cpu) ", end="")

    # Harmonic basis ``E``; packed ``B = [E, conj(E), mean, trend]`` is formed
    # only when infer, robust, CI, or CPU QR actually need the full design.
    gpu_single = use_gpu and opt.newopts.gpu_precision == "single"
    prec = "single" if gpu_single else "double"

    if opt["RunTimeDisp"]:
        print("solution ... ", end="")

    if opt["twodim"]:
        xraw = u + 1j * v
    else:
        xraw = u

    twodim = opt["twodim"]
    need_residual_host = opt["conf_int"] or not opt["nodiagn"]
    ols_gpu = use_gpu and opt.newopts.method == "ols"
    infer = opt.infer is not None
    has_prefilt = bool(opt.prefilt)
    # GPU complete OLS with no infer/CI/prefilt: fused FUV Gram (or tiled E), no full B.
    # PreFilt scales E columns; the packed Gram path does not apply it.
    skip_full_B = ols_gpu and not infer and not need_residual_host and not has_prefilt
    if t_offset and not skip_full_B:
        t = np.asarray(t, dtype=np.float64) + t_offset
        if tin is not t:
            tin = np.asarray(tin, dtype=np.float64) + t_offset
        t_offset = 0.0
    t_xp = t

    def _t_on_device():
        nonlocal t_xp
        if use_gpu and t_xp is t:
            t_xp = xp.asarray(t)
            if t_offset:
                t_xp = t_xp + t_offset
        return t_xp

    ci_extra = {}
    B = None
    E = None
    trend_col = None

    def _ensure_trend():
        nonlocal trend_col
        if opt["notrend"]:
            return None
        if trend_col is None:
            trend_col = (_t_on_device() - tref) / lor
        return trend_col

    def _make_E():
        nonlocal E, trend_col
        if E is None:
            E = ut_E_xp(
                xp,
                _t_on_device(),
                tref,
                cnstit.NR.frq,
                cnstit.NR.lind,
                lat,
                ngflgs,
                precision=prec,
                prefilt=opt.prefilt if opt.prefilt else None,
            )
            if trend_col is not None:
                trend_col = trend_col.astype(E.real.dtype, copy=False)
            elif not opt["notrend"]:
                trend_col = (t_xp - tref) / lor
                trend_col = trend_col.astype(E.real.dtype, copy=False)
        return E

    def _infer_pair():
        if not infer:
            return None, None
        return _infer_etil_columns(
            xp,
            t,
            tref,
            cnstit,
            lat,
            ngflgs,
            opt.prefilt,
            nt,
            coef.nR,
            opt.infer.approximate,
            "single" if gpu_single else "double",
        )

    if opt.newopts.method == "ols":
        if skip_full_B:
            m = None
            if ols_gpu and not gpu_single:
                t_arg = _t_on_device()
                tau = _ensure_trend()
                m = _complete_ols_gpu_from_fuv(
                    xp,
                    t_arg,
                    tref,
                    cnstit.NR.frq,
                    cnstit.NR.lind,
                    lat,
                    ngflgs,
                    xp.asarray(xraw),
                    trend_col=tau,
                    include_mean=True,
                    precision=prec,
                )
            if m is None:
                E = _make_E()
                xraw_solve = xp.asarray(xraw, dtype=E.dtype) if use_gpu else xraw
                m = _complete_ols_from_E(
                    xp,
                    E,
                    xraw_solve,
                    trend_col=trend_col,
                    include_mean=True,
                    use_ne=True,
                )
        else:
            E = _make_E()
            xraw_solve = xp.asarray(xraw, dtype=E.dtype) if use_gpu else xraw
            etilp, etilm = _infer_pair()
            B = _pack_harmonic_basis(
                xp,
                E,
                trend_col,
                include_mean=True,
                etilp=etilp,
                etilm=etilm,
            )
            m = _complete_ols(xp, B, xraw_solve, use_ne=bool(use_gpu))
        # Weights unused when conf_int=none (nodiagn); skip an nt-length host fill.
        W = np.ones(nt, dtype=np.float64) if need_residual_host else _ONES1
        m = asnumpy(m)
        if ols_gpu and need_residual_host:
            if opt["conf_int"]:
                ci_extra = _device_linear_ci_host(
                    xp,
                    asnumpy,
                    B,
                    m.reshape(-1, 1),
                    twodim,
                )
            else:
                ci_extra = {"xmod": _device_xmod_host(xp, asnumpy, B, m, twodim)}
            B = None
        elif need_residual_host:
            B = asnumpy(B)
        else:
            B = None
    elif use_gpu:
        # Robust IRLS on the device: the whole reweighting loop stays on the
        # GPU (B is already a device array). Host only coefficients and weights.
        E = _make_E()
        etilp, etilm = _infer_pair()
        B = _pack_harmonic_basis(
            xp,
            E,
            trend_col,
            include_mean=True,
            etilp=etilp,
            etilm=etilm,
        )
        rf = robustfit(B, xp.asarray(xraw, dtype=B.dtype), **opt.newopts.robust_kw)
        m = asnumpy(rf.b)
        W = asnumpy(rf.w)
        for _k in list(rf.keys()):
            if is_gpu_array(rf[_k]):
                rf[_k] = asnumpy(rf[_k])
        coef.rf = rf
        ols_like_w = np.allclose(W, 1.0)
        if need_residual_host:
            if opt["conf_int"]:
                w_kw = {} if ols_like_w else {"W": xp.asarray(W, dtype=B.real.dtype)}
                ci_extra = _device_linear_ci_host(
                    xp,
                    asnumpy,
                    B,
                    m.reshape(-1, 1),
                    twodim,
                    **w_kw,
                )
                B = None
            else:
                ci_extra = {"xmod": _device_xmod_host(xp, asnumpy, B, m, twodim)}
                B = None
        else:
            B = None
    else:
        E = _make_E()
        etilp, etilm = _infer_pair()
        B = _pack_harmonic_basis(
            xp,
            E,
            trend_col,
            include_mean=True,
            etilp=etilp,
            etilm=etilm,
        )
        rf = robustfit(B, xraw, **opt.newopts.robust_kw)
        m = rf.b
        W = rf.w
        coef.rf = rf
    # Promote a single-precision (complex64) GPU result to complex128 for the
    # host confidence/diagnostics pipeline, which expects double precision.
    if B is not None and B.dtype == np.complex64:
        B = B.astype(np.complex128)
    if m.dtype == np.complex64:
        m = np.asarray(m).astype(np.complex128)
    coef.weights = W

    if need_residual_host:
        if ci_extra:
            xmod = ci_extra["xmod"]
            if xmod.ndim == 2 and xmod.shape[1] == 1:
                xmod = xmod[:, 0]
        else:
            xmod = np.dot(B, m)  # Model fit.
            if not twodim:
                xmod = np.real(xmod)
        e = W * (xraw - xmod)  # Weighted residuals.
    else:
        xmod = None
        e = None

    nR, nNR = coef.nR, coef.nNR

    ap, am = ap_am_from_m(np, m, nNR, nR)
    Xu, Yu, Xv, Yv = xy_from_ap_am(np, ap, am, bool(opt["twodim"]))

    if not opt["twodim"]:
        coef["A"], _, _, coef["g"] = ut_cs2cep(Xu, Yu)
        Xv = []
        Yv = []

    else:
        packed = ut_cs2cep(Xu, Yu, Xv, Yv)
        coef["Lsmaj"], coef["Lsmin"], coef["theta"], coef["g"] = packed

    # Mean and trend.
    if opt["twodim"]:
        if opt["notrend"]:
            coef["umean"] = np.real(m[-1])
            coef["vmean"] = np.imag(m[-1])
        else:
            coef["umean"] = np.real(m[-2])
            coef["vmean"] = np.imag(m[-2])
            coef["uslope"] = np.real(m[-1]) / lor
            coef["vslope"] = np.imag(m[-1]) / lor
    else:
        if opt["notrend"]:
            coef["mean"] = np.real(m[-1])
        else:
            coef["mean"] = np.real(m[-2])
            coef["slope"] = np.real(m[-1]) / lor

    if opt.infer:
        apI, amI = infer_coupled_ap_am(np, ap, am, cnstit, nNR)
        XuI, YuI, XvI, YvI = xy_from_ap_am(np, apI, amI, bool(opt.twodim))

        if not opt.twodim:
            A, _, _, g = ut_cs2cep(XuI, YuI)
            coef.A = np.hstack((coef.A, A))
            coef.g = np.hstack((coef.g, g))
        else:
            Lsmaj, Lsmin, theta, g = ut_cs2cep(XuI, YuI, XvI, YvI)
            coef.Lsmaj = np.hstack((coef.Lsmaj, Lsmaj))
            coef.Lsmin = np.hstack((coef.Lsmin, Lsmin))
            coef.theta = np.hstack((coef.theta, theta))
            coef.g = np.hstack((coef.g, g))

    if opt["conf_int"]:
        coef = _confidence(
            coef,
            cnstit,
            opt,
            t,
            e,
            tin,
            elor,
            xraw,
            xmod,
            W,
            m,
            B,
            Xu,
            Yu,
            Xv,
            Yv,
            bhb_inv=ci_extra.get("bhb_inv"),
            btb_inv=ci_extra.get("btb_inv"),
        )

    # Diagnostics.
    if not opt["nodiagn"]:
        coef = ut_diagn(coef)
        # Adds a diagn dictionary, always sorted by energy.
        # This doesn't seem very useful.  Let's directly add the variables
        # to the base coef structure.  Then they can be sorted with everything
        # else.
        coef["PE"] = _PE(coef)
        coef["SNR"] = _SNR(coef)

    # Re-order constituents.
    coef = _reorder(coef, opt)
    # This might have added PE if it was not already present.

    coef.aux.rundescr = ut_rundescr(
        opt,
        coef.nNR,
        coef.nR,
        coef.nI,
        t,
        lat,
        lor=lor,
        nobs=nt,
    )

    if opt["RunTimeDisp"]:
        print("done.")

    return coef


def _reorder_many(out, order_constit, twodim):
    """Shared constituent order for a :func:`solve_many` result (axis 0)."""
    if order_constit == "frequency":
        ind = np.asarray(out.frq).argsort()
    elif order_constit == "SNR":
        E, N = energy_noise(np, twodim, out)
        with np.errstate(invalid="ignore", divide="ignore"):
            snr = E / N
        rank = snr if snr.ndim == 1 else np.nanmean(snr, axis=1)
        ind = np.argsort(rank)[::-1]
    elif order_constit == "PE":
        E, _ = energy_noise(np, twodim, out)
        pe = E if E.ndim == 1 else np.nansum(E, axis=1)
        ind = np.argsort(pe)[::-1]
    else:
        namelist = list(np.asarray(out.name))
        ind = np.array([namelist.index(name) for name in order_constit], dtype=int)

    keys = (
        "name",
        "frq",
        "A",
        "A_ci",
        "g",
        "g_ci",
        "Lsmaj",
        "Lsmaj_ci",
        "Lsmin",
        "Lsmin_ci",
        "theta",
        "theta_ci",
    )
    for key in keys:
        if key in out:
            out[key] = np.asarray(out[key])[ind]
    if "frq" in out.aux:
        out.aux.frq = np.asarray(out.aux.frq)[ind]
    out.aux.lind = np.asarray(out.aux.lind)[ind]
    return out


def _reorder(coef, opt):
    if opt["ordercnstit"] == "PE":
        # Default: order by decreasing energy.
        if "PE" not in coef:
            coef["PE"] = _PE(coef)
        ind = coef["PE"].argsort()[::-1]

    elif opt["ordercnstit"] == "frequency":
        ind = coef["aux"]["frq"].argsort()

    elif opt["ordercnstit"] == "SNR":
        # If we are here, we should be guaranteed to have SNR already.
        ind = coef["SNR"].argsort()[::-1]
    else:
        namelist = list(coef["name"])
        ilist = [namelist.index(name) for name in opt["ordercnstit"]]
        ind = np.array(ilist, dtype=int)

    arrays = "name PE SNR A A_ci g g_ci Lsmaj Lsmaj_ci Lsmin Lsmin_ci theta theta_ci"
    reorderlist = [a for a in arrays.split() if a in coef]

    for key in reorderlist:
        coef[key] = coef[key][ind]

    coef["aux"]["frq"] = coef["aux"]["frq"][ind]
    coef["aux"]["lind"] = coef["aux"]["lind"][ind]
    return coef


def _finite_minmax(a):
    """``(amin, amax)`` when *a* is all-finite; otherwise ``None``."""
    if a.size == 0:
        return None
    amin = float(a.min())
    amax = float(a.max())
    if np.isfinite(amin) and np.isfinite(amax):
        return amin, amax
    return None


def _float_invalid_mask(a):
    """Host float view plus invalid mask (NaN/inf and MaskedArray flags)."""
    if np.ma.isMaskedArray(a):
        data = np.asarray(np.ma.getdata(a), dtype=float)
        mask = np.ma.getmaskarray(a) | ~np.isfinite(data)
        return data, mask
    data = np.asarray(a, dtype=float)
    if data.dtype.kind == "f" and _finite_minmax(data) is not None:
        return data, None
    return data, ~np.isfinite(data)


def _times_equally_spaced(tin):
    """Match ``np.var(np.unique(np.diff(tin))) < eps`` without sorting when uniform."""
    eps = np.finfo(np.float64).eps
    if tin.size < 2:
        # ``np.var(np.unique(np.diff(tin)))`` is NaN for empty diffs, so not equi.
        return False
    n = tin.size
    dt0 = tin[1] - tin[0]
    span = tin[-1] - tin[0]
    expected = dt0 * (n - 1)
    # ``arange/24`` is uniform but ``span == dt0*(n-1)`` fails by a few ulps,
    # so the exact-identity check would always fall through to a full ``diff``.
    scale = max(abs(span), abs(expected), abs(dt0), 1.0)
    if dt0 != 0.0 and abs(span - expected) <= (
        4 * n * np.finfo(np.float64).eps * scale
    ):
        step = max(1, n >> 8)
        idx = np.arange(0, n, step)
        pred = tin[0] + idx * dt0
        tol = 4 * n * np.finfo(np.float64).eps * max(abs(dt0) * n, 1.0)
        if np.max(np.abs(tin[idx] - pred)) <= tol:
            return True
    dt = np.diff(tin)
    if dt.max() == dt.min():
        return True
    return bool(np.var(np.unique(dt)) < eps)


def _fill_slvinit_opt(twodim, opts):
    opt = Bunch(_SLVINIT_DEFAULTS)
    opt.twodim = twodim
    opt.update(opts)
    return opt


def _slvinit(tin, uin, vin, lat, **opts):
    if lat is None:
        raise ValueError("Latitude must be supplied")

    # Supporting only 1-D arrays for now; we can add "group"
    # support later.
    if tin.shape != uin.shape or tin.ndim != 1 or uin.ndim != 1:
        raise ValueError("t and u must be 1-D arrays")

    if vin is not None and vin.shape != uin.shape:
        raise ValueError("v must have the same shape as u")

    epoch = opts.get("epoch")
    want_gpu = bool(getattr(opts.get("newopts"), "gpu", False))
    numeric = (
        epoch is not None
        and isinstance(tin, np.ndarray)
        and isinstance(uin, np.ndarray)
        and not np.ma.isMaskedArray(tin)
        and not np.ma.isMaskedArray(uin)
        and (
            vin is None
            or (isinstance(vin, np.ndarray) and not np.ma.isMaskedArray(vin))
        )
        and tin.dtype.kind in "if"
        and uin.dtype.kind in "if"
    )
    if numeric:
        ofs = _epoch_offset(epoch)
        tin_f = tin if tin.dtype == np.float64 else np.asarray(tin, dtype=np.float64)
        uin_f = uin if uin.dtype == np.float64 else np.asarray(uin, dtype=np.float64)
        tr = _finite_minmax(tin_f)
        ur = _finite_minmax(uin_f)
        vr = True
        vin_f = vin
        if vin is not None:
            vin_f = (
                vin if vin.dtype == np.float64 else np.asarray(vin, dtype=np.float64)
            )
            vr = _finite_minmax(vin_f) is not None
        if tr is not None and ur is not None and vr:
            tmin, tmax = tr
            opt = _fill_slvinit_opt(vin is not None, opts)
            defer = bool(want_gpu and ofs)
            opt["_host_t_offset"] = ofs if defer else 0.0
            tin_abs = tin_f if defer else (tin_f if ofs == 0.0 else tin_f + ofs)
            t = tin_abs
            u = uin_f
            v = vin_f
            equi = _times_equally_spaced(tin_f)
            opt["equi"] = equi
            # ``ptp`` is min/max; already have those from the finite check.
            lor = tmax - tmin
            ntgood = tin_f.size
            elor = lor * ntgood / (ntgood - 1) if ntgood > 1 else lor
            tref = 0.5 * (float(tin_f[0]) + float(tin_f[-1])) + ofs
            return tin_abs, t, u, v, tref, lor, elor, opt

    opt = _fill_slvinit_opt(vin is not None, opts)

    # Step 0: apply epoch to time.
    tin = _normalize_time(tin, opts["epoch"])
    opt["_host_t_offset"] = 0.0

    # Step 1: drop invalid times. Step 2: drop invalid u/v. Avoid MaskedArray
    # construction on the all-finite path (typical GPU ``conf_int='none'``).
    tin, tmask = _float_invalid_mask(tin)
    uin, umask = _float_invalid_mask(uin)
    if tmask is not None:
        keep = ~tmask
        tin = tin[keep]
        uin = uin[keep]
        if umask is not None:
            umask = umask[keep]
    if vin is not None:
        vin, vmask = _float_invalid_mask(vin)
        if tmask is not None:
            vin = vin[keep]
            if vmask is not None:
                vmask = vmask[keep]
    else:
        vmask = None

    if umask is None and vmask is None:
        t = tin
        u = uin
        v = vin
    else:
        mask = umask if umask is not None else np.zeros(tin.shape, dtype=bool)
        if vmask is not None:
            mask = mask | vmask
        if mask.any():
            good = ~mask
            t = tin[good]
            u = uin[good]
            v = vin[good] if vin is not None else None
        else:
            t = tin
            u = uin
            v = vin

    # Now t, u, v, tin are clean ndarrays.

    # Are the times equally spaced? (based on times; u/v can still have been gappy)
    if _times_equally_spaced(tin):
        opt["equi"] = True
        lor = np.ptp(tin)
        ntgood = len(tin)
        elor = lor * ntgood / (ntgood - 1)
        tref = 0.5 * (tin[0] + tin[-1])
    else:
        opt["equi"] = False
        lor = np.ptp(t)
        nt = len(t)
        elor = lor * nt / (nt - 1)
        tref = 0.5 * (t[0] + t[-1])

    return tin, t, u, v, tref, lor, elor, opt
