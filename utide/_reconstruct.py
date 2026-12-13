import numpy as np

from ._backend import (
    ap_am_from_coef,
    asnumpy,
    energy_noise,
    get_xp_for_ngflgs,
    harmonic_sum,
)
from ._opts import (
    validate_epoch,
    validate_gpu,
    validate_min_pe,
    validate_min_snr,
    validate_reconstruct_constit,
    validate_verbose,
)
from ._time_conversion import _normalize_time
from .utilities import Bunch


def _require_t_1d(t):
    t = np.atleast_1d(t)
    if t.ndim != 1:
        raise ValueError("t must be a 1-D array")
    return t


def _constit_indices(names, constit):
    """Row indices in ``names`` for validated ``constit``, or None for all."""
    constit = validate_reconstruct_constit(constit)
    if constit is None:
        return None
    name_list = [str(c) for c in np.asarray(names)]
    present = set(name_list)
    missing = [c for c in constit if c not in present]
    if missing:
        raise ValueError(f"constit names not present in coef: {missing!r}")
    wanted = set(constit)
    return [i for i, c in enumerate(name_list) if c in wanted]


def reconstruct(
    t,
    coef,
    epoch=None,
    verbose=True,
    constit=None,
    min_SNR=2,
    min_PE=0,
    gpu=False,
):
    """
    Reconstruct a tidal signal.

    Parameters
    ----------
    t : array_like
        Time in days since ``epoch``, or array of datetime, np.datetime64, or pd.datetime
    coef : `Bunch`
        Data structure returned by `utide.solve`.
    epoch : {string, `datetime.date`, `datetime.datetime`}, if datenum is provided in t.
        Default `None` if `t` is `datetime`, `np.datetime64`, or `pd.datetime array.`
        Optional valid strings are
            - 'python' : if `t` is days since '0000-12-31'
            - 'matlab' : if `t` is days since '0000-00-00'
        Or, an arbitrary date in the form 'YYYY-MM-DD'.
    verbose : {True, False}, optional
        True to enable output message (default). False turns off all
        messages.
    constit : {None, array_like}, optional
        List of strings with standard letter abbreviations of
        tidal constituents, to be used in reconstruction if present
        in coef; alternative to the SNR and PE criteria.
    min_SNR : float, optional, default 2
        Include only the constituents with signal-to-noise SNR >= min_SNR,
        where SNR is based on the constituent confidence intervals in
        ``coef``.
    min_PE : float, optional, default 0
        Include only the constituents with percent energy PE >= min_PE,
        where PE is based on the amplitudes in ``coef``.
    gpu : {False, True}, optional
        If True, build the harmonic basis and apply the coefficients on the
        GPU via CuPy. If the stored nodal/phase flags have no GPU basis,
        :func:`warn_gpu_fallback` is emitted and NumPy is used. Default is
        False. See also :func:`utide.reconstruct_many` for predicting a whole
        `solve_many` result in one batched call.

    Returns
    -------
    tide : `Bunch`
        Scalar time series is returned as `tide.h`; a vector
        series as `tide.u`, `tide.v`.  Each is an ndarray with
        ``np.nan`` as the missing value.
        Most input kwargs are included: 'epoch', 'constit',
        'min_SNR', and 'min_PE'.
        The input time array is included as 't_in', and 't_mpl';
        the former is the original input time argument, and the
        latter is the time as a datenum from '0000-12-31'.  If 'epoch'
        is 'python', these will be identical, and the names will
        point to the same array.

    """

    epoch = validate_epoch(epoch)
    verbose = validate_verbose(verbose)
    constit = validate_reconstruct_constit(constit)
    min_SNR = validate_min_snr(min_SNR)
    min_PE = validate_min_pe(min_PE)
    gpu = validate_gpu(gpu)

    out = Bunch(t_in=t, epoch=epoch, constit=constit, min_SNR=min_SNR, min_PE=min_PE)
    t = _require_t_1d(t)
    t = _normalize_time(t, epoch)
    if epoch == "python":
        out.t_mpl = out.t_in
    else:
        out.t_mpl = t
    t = np.ma.masked_invalid(t)
    goodmask = ~np.ma.getmaskarray(t)
    t = t.compressed()

    u, v = _reconstruct(
        t,
        goodmask,
        coef,
        verbose=verbose,
        constit=constit,
        min_SNR=min_SNR,
        min_PE=min_PE,
        gpu=gpu,
    )

    if v is not None:
        out.u, out.v = u, v
    else:
        out.h = u
    return out


def _reconstruct(t, goodmask, coef, verbose, constit, min_SNR, min_PE, gpu=False):
    twodim = coef["aux"]["opt"]["twodim"]

    # Determine constituents to include.
    ind = _constit_indices(coef["name"], constit)
    if ind is None:
        if (min_SNR == 0 and min_PE == 0) or coef["aux"]["opt"]["nodiagn"]:
            ind = slice(None)
        else:
            E, N = energy_noise(np, twodim, coef)
            SNR = E / N
            PE = 100 * E / E.sum()
            with np.errstate(invalid="ignore"):
                ind = np.logical_and(SNR >= min_SNR, PE >= min_PE)

    ap, am = ap_am_from_coef(np, coef, twodim, ind)

    ngflgs = [
        coef["aux"]["opt"]["nodsatlint"],
        coef["aux"]["opt"]["nodsatnone"],
        coef["aux"]["opt"]["gwchlint"],
        coef["aux"]["opt"]["gwchnone"],
    ]

    if verbose:
        print("prep/calcs ... ", end="")

    fit = _basis_fit(
        t,
        coef["aux"]["reftime"],
        coef["aux"]["frq"][ind],
        coef["aux"]["lind"][ind],
        coef["aux"]["lat"],
        ngflgs,
        ap,
        am,
        gpu,
        f"reconstruct: ngflgs={list(ngflgs)} has no GPU basis",
    )

    # Mean (& trend).
    u = np.empty(goodmask.shape, dtype=float)
    u.fill(np.nan)
    trend = not coef["aux"]["opt"]["notrend"]

    if twodim:
        v = u.copy()
        u[goodmask] = np.real(fit) + coef["umean"]
        v[goodmask] = np.imag(fit) + coef["vmean"]
        if trend:
            u[goodmask] += coef["uslope"] * (t - coef["aux"]["reftime"])
            v[goodmask] += coef["vslope"] * (t - coef["aux"]["reftime"])

    else:
        u[goodmask] = np.real(fit) + coef["mean"]
        if trend:
            u[goodmask] += coef["slope"] * (t - coef["aux"]["reftime"])
        v = None

    if verbose:
        print("done.")

    return u, v


def _batched_coef_has_diagnostics(coefs, twodim):
    if twodim:
        return "Lsmaj_ci" in coefs and "Lsmin_ci" in coefs
    return "A_ci" in coefs


def _basis_fit(t, tref, frq, lind, lat, ngflgs, ap, am, gpu, reason):
    """Shared CPU/GPU ``E @ ap + conj(E) @ am`` (NumPy result)."""
    from ._harmonics_xp import ut_E_xp

    xp, _ = get_xp_for_ngflgs(gpu, ngflgs, reason)
    E = ut_E_xp(xp, xp.asarray(t), tref, frq, lind, lat, ngflgs)
    return asnumpy(harmonic_sum(xp, E, ap, am))


def _apply_snr_pe_mask(ap, am, coefs, twodim, min_SNR, min_PE):
    """Zero complex coefficients where SNR/PE fail (per series)."""
    E, N = energy_noise(np, twodim, coefs)
    SNR = E / N
    PE = 100 * E / np.nansum(E, axis=0, keepdims=True)
    with np.errstate(invalid="ignore"):
        mask = np.logical_and(SNR >= min_SNR, PE >= min_PE)
    return ap * mask, am * mask


def reconstruct_many(
    t,
    coefs,
    epoch=None,
    gpu=True,
    constit=None,
    min_SNR=2,
    min_PE=0,
):
    """
    Predict the tide for every series in a :func:`utide.solve_many` result.

    The harmonic basis is built once and applied to all series in one batched
    (optionally GPU) matmul -- the prediction counterpart of ``solve_many``.

    Parameters
    ----------
    t : array_like
        Times to predict at (days or datetime-like; same convention as the
        ``solve_many`` call that produced ``coefs``).
    coefs : `Bunch`
        The output of :func:`utide.solve_many` (scalar or 2-D).
    epoch : optional
        As in :func:`utide.solve`; needed when ``t`` is a float datenum.
    gpu : bool, optional
        Use the CuPy backend (default True). Requires CuPy with a working CUDA
        device; raises ``RuntimeError`` if ``gpu`` is True but CuPy/CUDA is
        unavailable (no silent CPU fallback). If the stored nodal/phase flags
        have no GPU basis, :func:`warn_gpu_fallback` is emitted and NumPy is
        used.
    constit : {None, array_like}, optional
        As in :func:`reconstruct`: include only these named constituents.
    min_SNR : float, optional
        As in :func:`reconstruct`. Requires per-series confidence intervals
        (``A_ci`` or ``Lsmaj_ci``/``Lsmin_ci``) on ``coefs``; otherwise all
        constituents are used, matching the scalar path when diagnostics are
        absent.
    min_PE : float, optional
        As in :func:`reconstruct`.

    Returns
    -------
    h : ndarray, shape (n_times, n_series)
        Predicted water level for each series (scalar / 1-D input).
    out : `Bunch`
        For 2-D (u, v) input: ``out.u`` and ``out.v``, each of shape
        (n_times, n_series), with mean and trend folded in.

    Notes
    -----
    Rows where ``t`` is NaN are not specially handled here (they yield NaN
    predictions); mask them on input if needed. As with the scalar path, a
    multi-band (per-series latitude) fit is predicted with a single basis at
    ``aux['lat']`` (the median latitude), which is accurate for bands of a
    couple of degrees.
    """
    epoch = validate_epoch(epoch)
    gpu = validate_gpu(gpu)
    constit = validate_reconstruct_constit(constit)
    min_SNR = validate_min_snr(min_SNR)
    min_PE = validate_min_pe(min_PE)

    aux = coefs["aux"]
    t = _normalize_time(_require_t_1d(t), epoch).astype(float)

    twodim = "Lsmaj" in coefs
    ap, am = ap_am_from_coef(np, coefs, twodim)

    names = np.asarray(coefs["name"])
    frq = np.asarray(coefs["frq"])
    lind = np.asarray(aux["lind"])
    keep = _constit_indices(names, constit)
    if keep is not None:
        keep = np.asarray(keep, dtype=int)
        ap, am = ap[keep], am[keep]
        frq, lind = frq[keep], lind[keep]
    elif (min_SNR == 0 and min_PE == 0) or not _batched_coef_has_diagnostics(
        coefs,
        twodim,
    ):
        pass
    else:
        ap, am = _apply_snr_pe_mask(ap, am, coefs, twodim, min_SNR, min_PE)

    ngflgs = aux["ngflgs"]
    fit = _basis_fit(
        t,
        aux["reftime"],
        frq,
        lind,
        aux["lat"],
        ngflgs,
        ap,
        am,
        gpu,
        f"reconstruct_many: ngflgs={list(ngflgs)} has no GPU basis",
    )
    if twodim:
        out = Bunch()
        out.u = fit.real + np.asarray(coefs["umean"])[None, :]
        out.v = fit.imag + np.asarray(coefs["vmean"])[None, :]
        if aux.get("trend"):
            dt = (t - aux["reftime"])[:, None]
            out.u = out.u + np.asarray(coefs["uslope"])[None, :] * dt
            out.v = out.v + np.asarray(coefs["vslope"])[None, :] * dt
        return out
    h = fit.real  # scalar am == conj(ap), so the sum is real
    h = h + np.asarray(coefs["mean"])[None, :]
    if aux.get("trend") and "slope" in coefs:
        h = h + np.asarray(coefs["slope"])[None, :] * (t - aux["reftime"])[:, None]
    return h
