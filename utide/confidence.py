"""
Confidence interval calculations for solve().

Includes a strictly private _confidence() function and
a more general ut_linci() function for linearized estimates
of ellipse parameter uncertainties.
"""

import warnings

import numpy as np

from utide._backend import (
    ap_am_from_m,
    asnumpy,
    infer_coupled_ap_am,
    is_gpu_array,
    warn_gpu_fallback,
    xy_from_ap_am,
)
from utide.ellipse_params import ut_cs2cep
from utide.periodogram import band_psd, freq_bands
from utide.utilities import complex_interp


def band_averaged_psd_by_constit(tin, t, e, elor, coef, opt):
    # Band-averaged (ba) spectral densities at each constituent freq.
    constits = coef.aux.frq
    if opt.equi:
        e_ = e
        if len(tin) > len(t):
            e_ = complex_interp(tin, t, e)
        ba = band_psd(tin, e_, constits, equi=True)

    else:
        ba = band_psd(t, e, constits, equi=False, frqosamp=opt.lsfrqosmp)

    # power [ (e units)^2 ] from spectral density [ (e units)^2 / cph ]
    df = 1 / (elor * 24)  # inverse of record length in hours
    ba.Puu *= df
    Puu = np.zeros_like(constits)
    Pvv = Puv = None

    if opt.twodim:
        ba.Pvv *= df
        ba.Puv *= df
        Pvv = np.zeros_like(constits)
        Puv = np.zeros_like(constits)

    for i, (lo, hi) in enumerate(ba.fbnd):
        inside = (constits >= lo) & (constits <= hi)
        Puu[inside] = ba.Puu[i]
        if opt.twodim:
            Pvv[inside] = ba.Pvv[i]
            Puv[inside] = ba.Puv[i]
    return Puu, Pvv, Puv


def cluster(x, ang=360):
    """
    Wrapping the values of x to +- ang/2 of x[0].
    """

    x = np.array(x)
    ha = ang / 2
    ofs = -x[0] + ha
    y = (x + ofs) % ang - ofs
    return y


def _is_PD(A):
    """
    Helper for nearestSPD.  Testing PD via the cholesky call is
    much faster than testing for negative eigenvalues.
    """
    try:
        np.linalg.cholesky(A)
        return True
    except np.linalg.LinAlgError:
        return False


def _numpy_inv_gram(gram):
    """Host ``inv`` of a small Gram so 2-D ``varXv`` matches ``_confidence``."""
    return np.linalg.inv(np.asarray(asnumpy(gram), dtype=np.complex128))


def nearestSPD(A):
    """
    Nearest Symmetric Positive Definite matrix to A.

    The Frobenius norm is used: the rms difference of the elements.

    Parameters
    ----------
    A : ndarray, 2-D
        Matrix that should be SPD, but might not be, perhaps because
        of floating point arithmetic, or limitations in the data
        available to estimate its elements.

    Returns
    -------
    Ahat : ndarray, 2-D
        (Almost) nearest positive definite matrix to A

    Notes
    -----
    From Higham: "The nearest symmetric positive semidefinite matrix in the
    Frobenius norm to an arbitrary real matrix A is shown to be (B + H)/2,
    where H is the symmetric polar factor of B=(A + A')/2."
    http://www.sciencedirect.com/science/article/pii/0024379588902236

    Code and docstring are based on the Matlab m-file by  John D'Errico:
    http://www.mathworks.com/matlabcentral/fileexchange/42885-nearestspd

    The tweaking method was changed to be more robust in the common
    pathological case, where more than one eigenvalue is near zero, and
    when one eigenvalue is exactly zero.  To be conservative, we are
    always nudging the diagonal to larger values.
    """

    # Ensure symmetry:
    B = (A + A.T) / 2

    # Symmetric polar factor, H: (in numpy svd, B = U S V, not U S V').
    U, S, V = np.linalg.svd(B)
    H = np.dot(V.T * S, V)

    Ahat = (B + H) / 2

    Ahat = (Ahat + Ahat.T) / 2

    # At this point, given floating point errors and differences
    # among algorithms, Ahat might be on the PD boundary, or too
    # close to it for some numerical operations. Adjust it:

    n = A.shape[0]
    k = 0
    # The "k == 0" is included to avoid a warning from
    # np.random.multivariate_normal, which seems to have a PD-detection
    # algorithm that occasionally fails on matrices that pass the
    # cholesky test.
    while k == 0 or not _is_PD(Ahat):
        k += 1
        # Tweaking strategy differs from D'Errico version.  It
        # is still a very small adjustment, but much larger than
        # his.
        # Eigvals are or can be complex dtype, so take abs().
        maxeig = np.abs(np.linalg.eigvals(Ahat)).max()
        Ahat[np.diag_indices(n)] += np.spacing(maxeig)
        # Normally no more than one adjustment will be needed.
        if k > 100:
            warnings.warn(
                "adjustment in nearestSPD did not converge; returning diagonal",
                stacklevel=2,
            )
            return np.diag(np.diag(A))
    return Ahat


def _confidence(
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
    *,
    bhb_inv=None,
    btb_inv=None,
):
    """
    This confidence interval calculation does not correspond
    to a single ut_ matlab function, but is based on code
    in ut_solv1 starting from the line

    '%% spectral power (Puu, Pvv, Puv) of residual'.

    It returns its first argument, the coef dictionary,
    with additional entries.
    """

    # Confidence Intervals.
    if not opt["white"]:
        Puu, Pvv, Puv = band_averaged_psd_by_constit(tin, t, e, elor, coef, opt)  # noqa

    # Make temporaries for quantities needed more than once.
    _Wx = W * xraw

    # Matlab is recalculating xmod here; but we already have it.
    # In the 1-D case xmod is only the real part, but in that
    # case _Wx is real, and we are taking the real part in the
    # end, so the imaginary part would not contribute anything.
    nt = len(xraw)
    nm = len(m) if B is None else B.shape[1]

    # Mean Square Misfit: Eq. 52 (mean squared error).
    varMSM = np.real(np.dot(xraw.conj(), _Wx) - np.dot(xmod.conj(), _Wx)) / (nt - nm)
    numer_p = (np.dot(xraw, _Wx) - np.dot(xmod, _Wx)) / (nt - nm)

    if bhb_inv is not None and btb_inv is not None:
        bhb_inv = np.asarray(bhb_inv, dtype=np.complex128)
        btb_inv = np.asarray(btb_inv, dtype=np.complex128)
        gamC = bhb_inv * varMSM
        gamP = btb_inv * numer_p
    else:
        _WB = W[:, np.newaxis] * B
        # Gamma_C: covariance Eq. 54.
        gamC = np.linalg.inv(np.dot(B.conj().T, _WB)) * varMSM
        # Gamma_P: pseudo-covariance Eq. 54.
        gamP = np.linalg.inv(np.dot(B.T, _WB)) * numer_p
        del _WB

    del _Wx

    # Eq. 55; convenient intermediate variables; see Eq. 51.
    Gall = gamC + gamP
    Hall = gamC - gamP

    nc = len(Xu)
    coef.g_ci = np.nan * np.ones_like(coef.g)
    if opt["twodim"]:
        coef.Lsmaj_ci = coef.g_ci.copy()
        coef.Lsmin_ci = coef.g_ci.copy()
        coef.theta_ci = coef.g_ci.copy()
        varcov_mCw = np.nan * np.ones((nc, 4, 4))
    else:
        coef.A_ci = coef.g_ci.copy()
        varcov_mCw = np.nan * np.ones((nc, 2, 2))

    if not opt["white"]:
        varcov_mCc = np.copy(varcov_mCw)

    for c in range(nc):
        G = np.array(
            [[Gall[c, c], Gall[c, c + nc]], [Gall[c + nc, c], Gall[c + nc, c + nc]]],
        )
        H = np.array(
            [[Hall[c, c], Hall[c, c + nc]], [Hall[c + nc, c], Hall[c + nc, c + nc]]],
        )
        varXu = np.real(G[0, 0] + G[1, 1] + 2 * G[0, 1]) / 2
        varYu = np.real(H[0, 0] + H[1, 1] - 2 * H[0, 1]) / 2

        if opt["twodim"]:
            varXv = np.real(H[0, 0] + H[1, 1] + 2 * H[0, 1]) / 2
            varYv = np.real(G[0, 0] + G[1, 1] - 2 * G[0, 1]) / 2

        if opt["linci"]:  # Linearized.
            if not opt["twodim"]:
                varcov_mCw[c, :, :] = np.diag(np.array([varXu, varYu]))
                if not opt["white"]:
                    den = varXu + varYu
                    varXu = Puu[c] * varXu / den
                    varYu = Puu[c] * varYu / den
                    varcov_mCc[c, :, :] = np.diag(np.array([varXu, varYu]))
                sig1, sig2 = ut_linci(Xu[c], Yu[c], np.sqrt(varXu), np.sqrt(varYu))
                coef["A_ci"][c] = 1.96 * sig1
                coef["g_ci"][c] = 1.96 * sig2
            else:
                varcov_mCw[c, :, :] = np.diag(np.array([varXu, varYu, varXv, varYv]))
                if not opt["white"]:
                    den = varXv + varYv
                    varXv = Pvv[c] * varXv / den
                    varYv = Pvv[c] * varYv / den
                    varcov_mCc[c, :, :] = np.diag(
                        np.array([varXu, varYu, varXv, varYv]),
                    )
                with np.errstate(invalid="ignore"):
                    sig1, sig2 = ut_linci(
                        Xu[c] + 1j * Xv[c],
                        Yu[c] + 1j * Yv[c],
                        np.sqrt(varXu) + 1j * np.sqrt(varXv),
                        np.sqrt(varYu) + 1j * np.sqrt(varYv),
                    )
                coef["Lsmaj_ci"][c] = 1.96 * np.real(sig1)
                coef["Lsmin_ci"][c] = 1.96 * np.imag(sig1)
                coef["g_ci"][c] = 1.96 * np.real(sig2)
                coef["theta_ci"][c] = 1.96 * np.imag(sig2)

        else:  # Monte Carlo.
            covXuYu = np.imag(H[0, 0] - H[0, 1] + H[1, 0] - H[1, 1]) / 2
            Duu = np.array([[varXu, covXuYu], [covXuYu, varYu]])
            varcov_mCw[c, :2, :2] = Duu

            if not opt.white:
                Duu = Puu[c] * Duu / np.trace(Duu)
                varcov_mCc[c, :2, :2] = Duu

            if not opt.twodim:
                if not opt.white:
                    varcov_mCc[c, :, :] = nearestSPD(varcov_mCc[c, :, :])
                    mCall = np.random.multivariate_normal(
                        (Xu[c], Yu[c]),
                        varcov_mCc[c],
                        opt.nrlzn,
                    )
                else:
                    mCall = np.random.multivariate_normal(
                        (Xu[c], Yu[c]),
                        varcov_mCw[c],
                        opt.nrlzn,
                    )
                A, _, _, g = ut_cs2cep(mCall)
                coef.A_ci[c] = (
                    1.96 * np.median(np.abs(A - np.median(A))) / 0.6745
                )  # noqa
                g[0] = coef.g[c]
                g = cluster(g, 360)
                coef.g_ci[c] = (
                    1.96 * np.median(np.abs(g - np.median(g))) / 0.6745
                )  # noqa
            else:
                covXvYv = np.imag(G[0, 0] - G[0, 1] + G[1, 0] - G[1, 1]) / 2
                Dvv = np.array([[varXv, covXvYv], [covXvYv, varYv]])
                varcov_mCw[c, 2:, 2:] = Dvv

                if not opt.white:
                    Dvv = Pvv[c] * Dvv / np.trace(Dvv)
                    varcov_mCc[c, 2:, 2:] = Dvv
                covXuXv = np.imag(-H[0, 0] - H[0, 1] - H[1, 0] - H[1, 1]) / 2
                covXuYv = np.real(G[0, 0] - G[1, 1]) / 2
                covYuXv = np.real(-H[0, 0] + H[1, 1]) / 2
                covYuYv = np.imag(-G[0, 0] + G[0, 1] + G[1, 0] - G[1, 1]) / 2
                Duv = np.array([[covXuXv, covXuYv], [covYuXv, covYuYv]])
                varcov_mCw[c, :2, 2:] = Duv
                varcov_mCw[c, 2:, :2] = Duv.T

                if not opt.white:
                    if np.abs(Duv).sum() > 0:
                        Duv = Puv[c] * Duv / np.abs(Duv).sum()
                        varcov_mCc[c, :2, 2:] = Duv
                        varcov_mCc[c, 2:, :2] = Duv.T
                    else:
                        varcov_mCc[c, :2, 2:] = 0
                        varcov_mCc[c, 2:, :2] = 0

                    varcov_mCc[c] = nearestSPD(varcov_mCc[c])
                    mCall = np.random.multivariate_normal(
                        (Xu[c], Yu[c], Xv[c], Yv[c]),
                        varcov_mCc[c],
                        opt.nrlzn,
                    )  # noqa
                else:
                    mCall = np.random.multivariate_normal(
                        (Xu[c], Yu[c], Xv[c], Yv[c]),
                        varcov_mCw[c],
                        opt.nrlzn,
                    )  # noqa
                Lsmaj, Lsmin, theta, g = ut_cs2cep(mCall)
                coef.Lsmaj_ci[c] = (
                    1.96 * np.median(np.abs(Lsmaj - np.median(Lsmaj))) / 0.6745
                )  # noqa
                coef.Lsmin_ci[c] = (
                    1.96 * np.median(np.abs(Lsmin - np.median(Lsmin))) / 0.6745
                )  # noqa
                theta[0] = coef.theta[c]
                theta = cluster(theta, 360)
                coef.theta_ci[c] = (
                    1.96 * np.median(np.abs(theta - np.median(theta))) / 0.6745
                )  # noqa
                g[0] = coef.g[c]
                g = cluster(g, 360)
                coef.g_ci[c] = (
                    1.96 * np.median(np.abs(g - np.median(g))) / 0.6745
                )  # noqa

    nNR = coef.nNR

    if opt.infer:
        ind = nc
        if opt.linci:
            for k, ref in enumerate(cnstit.R):
                varcov = varcov_mCw if opt.white else varcov_mCc
                varReap = 0.25 * varcov[nNR + k, 0, 0]
                varImap = 0.25 * varcov[nNR + k, 1, 1]
                if opt.twodim:
                    varReap += 0.25 * varcov[nNR + k, 3, 3]
                    varImap += 0.25 * varcov[nNR + k, 2, 2]
                rp = ref.I.Rp
                rm = ref.I.Rm
                varXuHH = (rp.real**2 + rm.real**2) * varReap + (
                    rp.imag**2 + rm.imag**2
                ) * varImap
                varYuHH = (rp.real**2 + rm.real**2) * varImap + (
                    rp.imag**2 + rm.imag**2
                ) * varReap
                for varX, varY in zip(varXuHH, varYuHH, strict=False):
                    if not opt.twodim:
                        sig1, sig2 = ut_linci(
                            Xu[nNR + k],
                            Yu[nNR + k],
                            np.sqrt(varX),
                            np.sqrt(varY),
                        )
                        coef.A_ci[ind] = 1.96 * sig1
                        coef.g_ci[ind] = 1.96 * sig2
                    else:
                        sig1, sig2 = ut_linci(
                            Xu[nNR + k] + 1j * Xv[nNR + k],
                            Yu[nNR + k] + 1j * Yv[nNR + k],
                            np.sqrt(varX) + 1j * np.sqrt(varY),
                            np.sqrt(varY) + 1j * np.sqrt(varX),
                        )
                        coef.Lsmaj_ci[ind] = 1.96 * sig1.real
                        coef.Lsmin_ci[ind] = 1.96 * sig1.imag
                        coef.g_ci[ind] = 1.96 * sig2.real
                        coef.theta_ci[ind] = 1.96 * sig2.imag
                    ind += 1
        else:
            ind = nc
            for k, ref in enumerate(cnstit.R):
                c = nNR + k
                if opt.twodim:
                    if not opt.white:
                        cov4 = nearestSPD(varcov_mCc[c])
                    else:
                        cov4 = varcov_mCw[c]
                    mcall = np.random.multivariate_normal(
                        (Xu[c], Yu[c], Xv[c], Yv[c]),
                        cov4,
                        opt.nrlzn,
                    )
                    ap_s = 0.5 * (
                        mcall[:, 0] + mcall[:, 3] + 1j * (mcall[:, 2] - mcall[:, 1])
                    )
                    am_s = 0.5 * (
                        mcall[:, 0] - mcall[:, 3] + 1j * (mcall[:, 2] + mcall[:, 1])
                    )
                    for ii in range(ref.nI):
                        ap_i = ref.I.Rp[ii] * ap_s
                        am_i = ref.I.Rm[ii] * am_s
                        xu_i = np.real(ap_i + am_i)
                        yu_i = -np.imag(ap_i - am_i)
                        xv_i = np.imag(ap_i + am_i)
                        yv_i = np.real(ap_i - am_i)
                        m_inf = np.column_stack([xu_i, yu_i, xv_i, yv_i])
                        lsmaj, lsmin, theta, g_s = ut_cs2cep(m_inf)
                        coef.Lsmaj_ci[ind] = (
                            1.96 * np.median(np.abs(lsmaj - np.median(lsmaj))) / 0.6745
                        )
                        coef.Lsmin_ci[ind] = (
                            1.96 * np.median(np.abs(lsmin - np.median(lsmin))) / 0.6745
                        )
                        theta[0] = coef.theta[ind]
                        theta = cluster(theta, 360)
                        coef.theta_ci[ind] = (
                            1.96 * np.median(np.abs(theta - np.median(theta))) / 0.6745
                        )
                        g_s[0] = coef.g[ind]
                        g_s = cluster(g_s, 360)
                        coef.g_ci[ind] = (
                            1.96 * np.median(np.abs(g_s - np.median(g_s))) / 0.6745
                        )
                        ind += 1
                else:
                    if not opt.white:
                        duu = nearestSPD(varcov_mCc[c, :2, :2])
                    else:
                        duu = varcov_mCw[c, :2, :2]
                    mcall = np.random.multivariate_normal(
                        (Xu[c], Yu[c]),
                        duu,
                        opt.nrlzn,
                    )
                    ap_s = 0.5 * (mcall[:, 0] - 1j * mcall[:, 1])
                    am_s = 0.5 * (mcall[:, 0] + 1j * mcall[:, 1])
                    for ii in range(ref.nI):
                        ap_i = ref.I.Rp[ii] * ap_s
                        am_i = ref.I.Rm[ii] * am_s
                        xu_i = np.real(ap_i + am_i)
                        yu_i = -np.imag(ap_i - am_i)
                        m_inf = np.column_stack([xu_i, yu_i])
                        a_s, _, _, g_s = ut_cs2cep(m_inf)
                        coef.A_ci[ind] = (
                            1.96 * np.median(np.abs(a_s - np.median(a_s))) / 0.6745
                        )
                        g_s[0] = coef.g[ind]
                        g_s = cluster(g_s, 360)
                        coef.g_ci[ind] = (
                            1.96 * np.median(np.abs(g_s - np.median(g_s))) / 0.6745
                        )
                        ind += 1

    return coef


def _ci_nrows(nNR, cnstit, infer):
    if not infer:
        return nNR
    nI = sum(ref.nI for ref in cnstit.R)
    return nNR + len(cnstit.R) + nI


def _coef_append_inferred(coef, m, cnstit, nNR, nR, twodim):
    """Append inferred amplitudes/phases to *coef* (mirrors :func:`solve` post-fit)."""
    ap, am = ap_am_from_m(np, m, nNR, nR)
    ap_i, am_i = infer_coupled_ap_am(np, ap, am, cnstit, nNR)
    xu_i, yu_i, xv_i, yv_i = xy_from_ap_am(np, ap_i, am_i, twodim)
    if twodim:
        ls = ut_cs2cep(xu_i, yu_i, xv_i, yv_i)
        coef.Lsmaj = np.hstack((coef.Lsmaj, ls[0]))
        coef.Lsmin = np.hstack((coef.Lsmin, ls[1]))
        coef.theta = np.hstack((coef.theta, ls[2]))
        coef.g = np.hstack((coef.g, ls[3]))
    else:
        a_i, _, _, g_i = ut_cs2cep(xu_i, yu_i)
        coef.A = np.hstack((coef.A, a_i))
        coef.g = np.hstack((coef.g, g_i))


def _hann_periodic(xp, n, dtype):
    k = xp.arange(n, dtype=xp.float64)
    return (0.5 - 0.5 * xp.cos(2 * xp.pi * k / n)).astype(dtype, copy=False)


def _psd_axis0(xp, e, window, fs):
    e = e - e.mean(axis=0, keepdims=True)
    e = e * window.reshape((e.shape[0],) + (1,) * (e.ndim - 1))
    cs = xp.abs(xp.fft.rfft(e, axis=0)) ** 2
    scale = xp.ones((cs.shape[0],) + (1,) * (cs.ndim - 1), dtype=cs.dtype)
    if cs.shape[0] > 2:
        scale[1:-1] = 2
    psdnorm = (1.0 / fs) * (1.0 / xp.sum(window**2))
    return cs * scale * psdnorm


def _psd_axis0_cross(xp, e, window, fs):
    e = e - e.mean(axis=0, keepdims=True)
    e = e * window.reshape((e.shape[0],) + (1,) * (e.ndim - 1))
    cs = xp.conj(xp.fft.rfft(xp.real(e), axis=0)) * xp.fft.rfft(xp.imag(e), axis=0)
    scale = xp.ones((cs.shape[0],) + (1,) * (cs.ndim - 1), dtype=cs.real.dtype)
    if cs.shape[0] > 2:
        scale[1:-1] = 2
    psdnorm = (1.0 / fs) * (1.0 / xp.sum(window**2))
    return cs * scale * psdnorm


def _fbndavg_axis0(xp, P, allfrq, cfrq):
    nfreq = P.shape[0]
    i_constit = np.round(np.interp(cfrq, allfrq, np.arange(nfreq))).astype(int)
    i_constit = np.clip(i_constit, 0, nfreq - 1)
    P = P.copy()
    P[xp.asarray(i_constit)] = xp.nan
    nb = len(freq_bands)
    rest = P.shape[1:]
    av = xp.empty((nb,) + rest, dtype=P.real.dtype)
    for k, (f0, f1) in enumerate(freq_bands):
        i0, i1 = np.searchsorted(allfrq, [f0, f1])
        i1 = min(nfreq, int(i1) + 1)
        av[k] = xp.nanmean(xp.real(P[i0:i1]), axis=0)
    return av


def _psd_constits_from_bands(xp, band_av, cfrq, n_series):
    nc = len(cfrq)
    out = xp.zeros((nc, n_series), dtype=band_av.dtype)
    cfrq = np.asarray(cfrq, dtype=float)
    for i, (lo, hi) in enumerate(freq_bands):
        inside = np.flatnonzero((cfrq >= lo) & (cfrq <= hi))
        if not inside.size:
            continue
        val = band_av[i]
        for j in inside:
            out[int(j)] = val
    return out


def band_averaged_psd_equi_xp(xp, t, e, elor, cfrq):
    """Equispaced residual band PSD on ``xp``; ``e`` is ``(nt,)`` or ``(nt, S)``."""
    t_h = np.asarray(asnumpy(t), dtype=float).reshape(-1)
    nt = e.shape[0]
    if nt % 2:
        e = e[:-1]
        t_h = t_h[:-1]
        nt -= 1
    hn = _hann_periodic(xp, nt, e.real.dtype)
    dt = 24.0 * float(t_h[1] - t_h[0])
    fs = 1.0 / dt
    allfrq = np.arange(nt // 2 + 1, dtype=float) / (nt * dt)
    cfrq = np.asarray(asnumpy(cfrq), dtype=float)
    n_series = 1 if e.ndim == 1 else e.shape[1]
    puu_b = _fbndavg_axis0(xp, _psd_axis0(xp, xp.real(e), hn, fs), allfrq, cfrq)
    puu = _psd_constits_from_bands(xp, puu_b, cfrq, n_series)
    puu = puu * (1.0 / (elor * 24.0))
    kind = getattr(e.dtype, "kind", "f")
    if kind != "c":
        return puu, None, None
    pvv_b = _fbndavg_axis0(xp, _psd_axis0(xp, xp.imag(e), hn, fs), allfrq, cfrq)
    puv_b = _fbndavg_axis0(xp, _psd_axis0_cross(xp, e, hn, fs), allfrq, cfrq)
    pvv = _psd_constits_from_bands(xp, pvv_b, cfrq, n_series) * (1.0 / (elor * 24.0))
    puv = _psd_constits_from_bands(xp, puv_b, cfrq, n_series) * (1.0 / (elor * 24.0))
    return puu, pvv, puv


def _ut_linci_xp(xp, X, Y, sigX, sigY, twodim):
    Xu = xp.real(X)
    sigXu = xp.real(sigX)
    Yu = xp.real(Y)
    sigYu = xp.real(sigY)
    Xv = xp.imag(X)
    sigXv = xp.imag(sigX)
    Yv = xp.imag(Y)
    sigYv = xp.imag(sigY)

    rp = 0.5 * xp.sqrt((Xu + Yv) ** 2 + (Xv - Yu) ** 2)
    rm = 0.5 * xp.sqrt((Xu - Yv) ** 2 + (Xv + Yu) ** 2)
    sigXu2 = sigXu**2
    sigYu2 = sigYu**2
    sigXv2 = sigXv**2
    sigYv2 = sigYv**2

    ex = (Xu + Yv) / rp
    fx = (Xu - Yv) / rm
    gx = (Yu - Xv) / rp
    hx = (Yu + Xv) / rm

    dXu2 = (0.25 * (ex + fx)) ** 2
    dYu2 = (0.25 * (gx + hx)) ** 2
    dXv2 = (0.25 * (hx - gx)) ** 2
    dYv2 = (0.25 * (ex - fx)) ** 2
    sig1 = xp.sqrt(dXu2 * sigXu2 + dYu2 * sigYu2 + dXv2 * sigXv2 + dYv2 * sigYv2)

    rn = 2 * (Xu * Yu + Xv * Yv)
    rd = Xu**2 - Yu**2 + Xv**2 - Yv**2
    den = rn**2 + rd**2
    dXu2 = ((rd * Yu - rn * Xu) / den) ** 2
    dYu2 = ((rd * Xu + rn * Yu) / den) ** 2
    dXv2 = ((rd * Yv - rn * Xv) / den) ** 2
    dYv2 = ((rd * Xv + rn * Yv) / den) ** 2
    sig2 = (180 / np.pi) * xp.sqrt(
        dXu2 * sigXu2 + dYu2 * sigYu2 + dXv2 * sigXv2 + dYv2 * sigYv2,
    )

    if not twodim:
        return sig1, sig2

    dXu2 = (0.25 * (ex - fx)) ** 2
    dYu2 = (0.25 * (gx - hx)) ** 2
    dXv2 = (0.25 * (hx + gx)) ** 2
    dYv2 = (0.25 * (ex + fx)) ** 2
    sig1 = sig1 + 1j * xp.sqrt(
        dXu2 * sigXu2 + dYu2 * sigYu2 + dXv2 * sigXv2 + dYv2 * sigYv2,
    )

    rn = 2.0 * (Xu * Xv + Yu * Yv)
    rd = Xu**2 + Yu**2 - (Xv**2 + Yv**2)
    den = rn**2 + rd**2
    dXu2 = ((rd * Xv - rn * Xu) / den) ** 2
    dYu2 = ((rd * Yv - rn * Yu) / den) ** 2
    dXv2 = ((rd * Xu + rn * Xv) / den) ** 2
    dYv2 = ((rd * Yu + rn * Yv) / den) ** 2
    sig2 = sig2 + 1j * (180 / np.pi) * xp.sqrt(
        dXu2 * sigXu2 + dYu2 * sigYu2 + dXv2 * sigXv2 + dYv2 * sigYv2,
    )
    return sig1, sig2


def _infer_linear_ci_xp(
    xp,
    Xu,
    Yu,
    Xv,
    Yv,
    var_xu,
    var_yu,
    var_xv,
    var_yv,
    cnstit,
    nNR,
    twodim,
):
    """Linear inferred-row CIs; ``Xu`` etc. are ``(nc, S)``."""
    parts_a = []
    parts_g = []
    parts_maj = []
    parts_min = []
    parts_th = []
    for k, ref in enumerate(cnstit.R):
        rp = xp.asarray(ref.I.Rp)
        rm = xp.asarray(ref.I.Rm)
        var_reap = 0.25 * var_xu[nNR + k]
        var_imap = 0.25 * var_yu[nNR + k]
        if twodim:
            var_reap = var_reap + 0.25 * var_yv[nNR + k]
            var_imap = var_imap + 0.25 * var_xv[nNR + k]
        coef_re = xp.real(rp) ** 2 + xp.real(rm) ** 2
        coef_im = xp.imag(rp) ** 2 + xp.imag(rm) ** 2
        var_x = (
            coef_re[:, None] * var_reap[None, :] + coef_im[:, None] * var_imap[None, :]
        )
        var_y = (
            coef_re[:, None] * var_imap[None, :] + coef_im[:, None] * var_reap[None, :]
        )
        xu = Xu[nNR + k]
        yu = Yu[nNR + k]
        if not twodim:
            sig1, sig2 = _ut_linci_xp(
                xp,
                xu[None, :],
                yu[None, :],
                xp.sqrt(var_x),
                xp.sqrt(var_y),
                False,
            )
            parts_a.append(1.96 * sig1)
            parts_g.append(1.96 * sig2)
        else:
            xv = Xv[nNR + k]
            yv = Yv[nNR + k]
            sig1, sig2 = _ut_linci_xp(
                xp,
                xu[None, :] + 1j * xv[None, :],
                yu[None, :] + 1j * yv[None, :],
                xp.sqrt(var_x) + 1j * xp.sqrt(var_y),
                xp.sqrt(var_y) + 1j * xp.sqrt(var_x),
                True,
            )
            parts_maj.append(1.96 * xp.real(sig1))
            parts_min.append(1.96 * xp.imag(sig1))
            parts_g.append(1.96 * xp.real(sig2))
            parts_th.append(1.96 * xp.imag(sig2))
    if not parts_g:
        z = xp.zeros((0, Xu.shape[1]), dtype=Xu.real.dtype)
        if twodim:
            return z, z, z, z
        return z, z
    if twodim:
        return (
            xp.vstack(parts_maj),
            xp.vstack(parts_min),
            xp.vstack(parts_th),
            xp.vstack(parts_g),
        )
    return xp.vstack(parts_a), xp.vstack(parts_g)


def linear_ci_from_grams(
    xp,
    xraw,
    xmod,
    bhb_inv,
    btb_inv,
    Xu,
    Yu,
    Xv,
    Yv,
    *,
    twodim,
    white,
    W=None,
    tin=None,
    t=None,
    elor=None,
    frq=None,
    equi=True,
    infer=False,
    cnstit=None,
    nNR=None,
    clip_var=False,
    want_gpu=False,
):
    """Linear CIs from device/host Gram inverses and ``xmod`` (complete series).

    Returns host ``(n_ci, S)`` arrays. Colored non-uniform times fall back to
    NumPy (Lomb–Scargle) with :func:`warn_gpu_fallback` when ``want_gpu``.
    """
    if want_gpu and (not white) and (not equi):
        warn_gpu_fallback(
            "colored linear CI for non-uniform times uses host Lomb-Scargle",
        )
        return linear_ci_from_grams(
            np,
            asnumpy(xraw),
            asnumpy(xmod),
            asnumpy(bhb_inv),
            asnumpy(btb_inv),
            asnumpy(Xu),
            asnumpy(Yu),
            None if Xv is None else asnumpy(Xv),
            None if Yv is None else asnumpy(Yv),
            twodim=twodim,
            white=white,
            W=None if W is None else asnumpy(W),
            tin=tin,
            t=t,
            elor=elor,
            frq=frq,
            equi=equi,
            infer=infer,
            cnstit=cnstit,
            nNR=nNR,
            clip_var=clip_var,
            want_gpu=False,
        )

    xraw = xp.asarray(xraw)
    xmod = xp.asarray(xmod)
    if xraw.ndim == 1:
        xraw = xraw.reshape(-1, 1)
    if xmod.ndim == 1:
        xmod = xmod.reshape(-1, 1)
    if not twodim:
        xmod = xp.real(xmod)
        xraw = xp.real(xraw)
    Xu = xp.asarray(Xu)
    Yu = xp.asarray(Yu)
    if Xu.ndim == 1:
        Xu = Xu.reshape(-1, 1)
        Yu = Yu.reshape(-1, 1)
    if twodim:
        Xv = xp.asarray(Xv)
        Yv = xp.asarray(Yv)
        if Xv.ndim == 1:
            Xv = Xv.reshape(-1, 1)
            Yv = Yv.reshape(-1, 1)
    nc, s_count = Xu.shape
    frq_all = None if frq is None else np.asarray(asnumpy(frq), dtype=float).reshape(-1)
    frq = None if frq_all is None else frq_all[:nc]
    nt = xraw.shape[0]
    bhb_inv = xp.asarray(bhb_inv)
    btb_inv = xp.asarray(btb_inv)
    nm = bhb_inv.shape[0]
    if W is None:
        wx = xraw
    else:
        w = xp.asarray(W)
        if w.ndim == 1:
            w = w.reshape(-1, 1)
        wx = w * xraw
    dof = nt - nm
    # Same residual moments as ``_confidence``: MSM uses conj, Gamma_P does not.
    var_msm = (
        xp.real(xp.sum(xp.conj(xraw) * wx, axis=0) - xp.sum(xp.conj(xmod) * wx, axis=0))
        / dof
    )
    numer_p = (xp.sum(xraw * wx, axis=0) - xp.sum(xmod * wx, axis=0)) / dof
    gam_c = bhb_inv[:, :, None] * var_msm[None, None, :]
    gam_p = btb_inv[:, :, None] * numer_p[None, None, :]
    gall = gam_c + gam_p
    hall = gam_c - gam_p
    idx = xp.arange(nc)
    g00 = xp.reshape(gall[idx, idx, :], (nc, s_count))
    g01 = xp.reshape(gall[idx, idx + nc, :], (nc, s_count))
    g11 = xp.reshape(gall[idx + nc, idx + nc, :], (nc, s_count))
    h00 = xp.reshape(hall[idx, idx, :], (nc, s_count))
    h01 = xp.reshape(hall[idx, idx + nc, :], (nc, s_count))
    h11 = xp.reshape(hall[idx + nc, idx + nc, :], (nc, s_count))
    var_xu = xp.real(g00 + g11 + 2 * g01) / 2
    var_yu = xp.real(h00 + h11 - 2 * h01) / 2
    if clip_var:
        var_xu = xp.maximum(var_xu, 0)
        var_yu = xp.maximum(var_yu, 0)
    var_xv = var_yv = None
    if twodim:
        var_xv = xp.real(h00 + h11 + 2 * h01) / 2
        var_yv = xp.real(g00 + g11 - 2 * g01) / 2
        if clip_var:
            var_xv = xp.maximum(var_xv, 0)
            var_yv = xp.maximum(var_yv, 0)

    if not white:
        if W is None:
            e = xraw - xmod
        else:
            e = w * (xraw - xmod)
        if equi:
            puu, pvv, _puv = band_averaged_psd_equi_xp(
                xp,
                t if t is not None else tin,
                e,
                elor,
                frq_all if frq_all is not None else frq,
            )
            puu = xp.reshape(puu, (-1, s_count))[:nc]
            if pvv is not None:
                pvv = xp.reshape(pvv, (-1, s_count))[:nc]
        else:
            from .utilities import Bunch

            e_h = asnumpy(e)
            tin_h = np.asarray(tin)
            t_h = np.asarray(t)
            stub_coef = Bunch(aux=Bunch(frq=np.asarray(frq, dtype=float)))
            stub_opt = Bunch(twodim=twodim, equi=False, lsfrqosmp=1, white=False)
            puu_h = np.empty((e_h.shape[1], nc))
            pvv_h = np.empty_like(puu_h) if twodim else None
            for s in range(e_h.shape[1]):
                p_s, pv_s, _pu_s = band_averaged_psd_by_constit(
                    tin_h,
                    t_h,
                    e_h[:, s],
                    elor,
                    stub_coef,
                    stub_opt,
                )
                puu_h[s] = p_s
                if twodim:
                    pvv_h[s] = pv_s
            puu = xp.asarray(puu_h.T)
            pvv = None if pvv_h is None else xp.asarray(pvv_h.T)
        ctx = getattr(xp, "errstate", np.errstate)
        with ctx(invalid="ignore", divide="ignore"):
            if not twodim:
                puu = xp.reshape(puu, (nc, s_count))
                den = var_xu + var_yu
                var_xu = puu * var_xu / den
                var_yu = puu * var_yu / den
            else:
                pvv = xp.reshape(pvv, (nc, s_count))
                den2 = var_xv + var_yv
                var_xv = pvv * var_xv / den2
                var_yv = pvv * var_yv / den2

    if not twodim:
        sig1, sig2 = _ut_linci_xp(xp, Xu, Yu, xp.sqrt(var_xu), xp.sqrt(var_yu), False)
        a_ci = 1.96 * sig1
        g_ci = 1.96 * sig2
        if infer and cnstit is not None:
            a_i, g_i = _infer_linear_ci_xp(
                xp,
                Xu,
                Yu,
                None,
                None,
                var_xu,
                var_yu,
                None,
                None,
                cnstit,
                nNR,
                False,
            )
            a_ci = xp.vstack((a_ci, a_i))
            g_ci = xp.vstack((g_ci, g_i))
        return asnumpy(a_ci).astype(np.float64, copy=False), asnumpy(g_ci).astype(
            np.float64,
            copy=False,
        )

    ctx = getattr(xp, "errstate", np.errstate)
    with ctx(invalid="ignore", divide="ignore"):
        sig1, sig2 = _ut_linci_xp(
            xp,
            Xu + 1j * Xv,
            Yu + 1j * Yv,
            xp.sqrt(var_xu) + 1j * xp.sqrt(var_xv),
            xp.sqrt(var_yu) + 1j * xp.sqrt(var_yv),
            True,
        )
    lsmaj_ci = 1.96 * xp.real(sig1)
    lsmin_ci = 1.96 * xp.imag(sig1)
    g_ci = 1.96 * xp.real(sig2)
    theta_ci = 1.96 * xp.imag(sig2)
    if infer and cnstit is not None:
        maj_i, min_i, th_i, g_i = _infer_linear_ci_xp(
            xp,
            Xu,
            Yu,
            Xv,
            Yv,
            var_xu,
            var_yu,
            var_xv,
            var_yv,
            cnstit,
            nNR,
            True,
        )
        lsmaj_ci = xp.vstack((lsmaj_ci, maj_i))
        lsmin_ci = xp.vstack((lsmin_ci, min_i))
        theta_ci = xp.vstack((theta_ci, th_i))
        g_ci = xp.vstack((g_ci, g_i))
    return (
        asnumpy(lsmaj_ci).astype(np.float64, copy=False),
        asnumpy(lsmin_ci).astype(np.float64, copy=False),
        asnumpy(theta_ci).astype(np.float64, copy=False),
        asnumpy(g_ci).astype(np.float64, copy=False),
    )


def batch_linear_confidence(
    B,
    M,
    X,
    Xu,
    Yu,
    Xv,
    Yv,
    twodim,
    *,
    tin,
    t,
    elor,
    frq,
    equi=True,
    white=False,
    lsfrqosmp=1,
    bhb_inv=None,
    btb_inv=None,
    xmod=None,
    xp=None,
    infer=False,
    cnstit=None,
    nNR=None,
    want_gpu=False,
    W=None,
):
    """Linear OLS confidence intervals for many series sharing one design matrix.

      Matches :func:`_confidence` with uniform weights (batched OLS). Only valid
      for complete (non-gappy) rows.

    Optional ``bhb_inv``, ``btb_inv``, and ``xmod`` skip reconstruction from a
    full ``B`` matrix (e.g. after GPU Gram/fit on device). Residual spectra use
    ``xmod`` and observations only, not ``B``.

    When ``xp`` is a GPU module (or Gram/``xmod`` live on device), the linear
    path stays on that module. CPU callers omit ``xp`` and keep the NumPy path.
    """
    from .utilities import Bunch

    use_xp = xp is not None and xp is not np
    if not use_xp and any(
        is_gpu_array(a) for a in (xmod, bhb_inv, btb_inv) if a is not None
    ):
        from utide._backend import get_array_module

        xp = get_array_module(xmod, bhb_inv, btb_inv)
        use_xp = xp is not np
    if use_xp:
        if xmod is None:
            if B is None:
                raise ValueError("device linear CI needs xmod or B")
            Md = xp.asarray(M)
            xmod = B @ Md
            if not twodim:
                xmod = xp.real(xmod)
        if bhb_inv is None or btb_inv is None:
            if B is None:
                raise ValueError("device linear CI needs Gram inverses or B")
            bhb_inv = xp.asarray(_numpy_inv_gram(B.conj().T @ B))
            btb_inv = xp.asarray(_numpy_inv_gram(B.T @ B))
        return linear_ci_from_grams(
            xp,
            X,
            xmod,
            bhb_inv,
            btb_inv,
            Xu,
            Yu,
            Xv,
            Yv,
            twodim=twodim,
            white=white,
            W=W,
            tin=tin,
            t=t,
            elor=elor,
            frq=frq,
            equi=equi,
            infer=infer,
            cnstit=cnstit,
            nNR=nNR,
            clip_var=False,
            want_gpu=True,
        )

    M = np.asarray(M, dtype=np.complex128)
    X = np.asarray(X)
    _, s_count = M.shape
    nc = Xu.shape[0]
    nm = M.shape[0]

    if xmod is not None:
        xmod = np.asarray(xmod)
        if xmod.dtype == np.complex64:
            xmod = xmod.astype(np.complex128)
        nt = xmod.shape[0]
    else:
        B = np.asarray(B, dtype=np.complex128)
        nt, nm = B.shape
        xmod = B @ M

    if twodim:
        xraw = X.astype(np.complex128)
    else:
        xmod = np.real(xmod)
        xraw = np.real(X)

    wx = xraw
    dof = nt - nm
    var_msm = (
        np.real(np.sum(np.conj(xraw) * wx, axis=0) - np.sum(np.conj(xmod) * wx, axis=0))
        / dof
    )
    numer_p = (np.sum(xraw * wx, axis=0) - np.sum(xmod * wx, axis=0)) / dof

    try:
        if bhb_inv is None or btb_inv is None:
            B = np.asarray(B, dtype=np.complex128)
            bhb_inv = np.linalg.inv(B.conj().T @ B)
            btb_inv = np.linalg.inv(B.T @ B)
        else:
            bhb_inv = np.asarray(bhb_inv, dtype=np.complex128)
            btb_inv = np.asarray(btb_inv, dtype=np.complex128)
    except np.linalg.LinAlgError:
        nan = np.nan
        if twodim:
            return (
                np.full((nc, s_count), nan),
                np.full((nc, s_count), nan),
                np.full((nc, s_count), nan),
                np.full((nc, s_count), nan),
            )
        return np.full((nc, s_count), nan), np.full((nc, s_count), nan)

    gam_c = bhb_inv[:, :, np.newaxis] * var_msm[np.newaxis, np.newaxis, :]
    gam_p = btb_inv[:, :, np.newaxis] * numer_p[np.newaxis, np.newaxis, :]
    gall = gam_c + gam_p
    hall = gam_c - gam_p

    puu = pvv = puv = None
    if not white:
        stub_coef = Bunch(aux=Bunch(frq=np.asarray(frq, dtype=float)))
        stub_opt = Bunch(twodim=twodim, equi=equi, lsfrqosmp=lsfrqosmp, white=white)
        puu = np.empty((s_count, nc))
        pvv = np.empty((s_count, nc)) if twodim else None
        puv = np.empty((s_count, nc)) if twodim else None
        e_all = wx - xmod if twodim else (xraw - xmod)
        for s in range(s_count):
            e_s = e_all[:, s]
            p_s, pv_s, pu_s = band_averaged_psd_by_constit(
                tin,
                t,
                e_s,
                elor,
                stub_coef,
                stub_opt,
            )
            puu[s, :] = p_s
            if twodim:
                pvv[s, :] = pv_s
                puv[s, :] = pu_s

    g_ci = np.full((nc, s_count), np.nan)
    if twodim:
        lsmaj_ci = g_ci.copy()
        lsmin_ci = g_ci.copy()
        theta_ci = g_ci.copy()
    else:
        a_ci = g_ci.copy()

    for c in range(nc):
        g00 = gall[c, c, :]
        g01 = gall[c, c + nc, :]
        g11 = gall[c + nc, c + nc, :]
        h00 = hall[c, c, :]
        h01 = hall[c, c + nc, :]
        h11 = hall[c + nc, c + nc, :]
        for s in range(s_count):
            var_xu = np.real(g00[s] + g11[s] + 2 * g01[s]) / 2
            var_yu = np.real(h00[s] + h11[s] - 2 * h01[s]) / 2
            if not twodim:
                if not white:
                    den = var_xu + var_yu
                    var_xu = puu[s, c] * var_xu / den
                    var_yu = puu[s, c] * var_yu / den
                sig1, sig2 = ut_linci(
                    Xu[c, s],
                    Yu[c, s],
                    np.sqrt(var_xu),
                    np.sqrt(var_yu),
                )
                a_ci[c, s] = 1.96 * sig1
                g_ci[c, s] = 1.96 * sig2
            else:
                var_xv = np.real(h00[s] + h11[s] + 2 * h01[s]) / 2
                var_yv = np.real(g00[s] + g11[s] - 2 * g01[s]) / 2
                if not white:
                    den = var_xv + var_yv
                    var_xv = pvv[s, c] * var_xv / den
                    var_yv = pvv[s, c] * var_yv / den
                with np.errstate(invalid="ignore"):
                    sig1, sig2 = ut_linci(
                        Xu[c, s] + 1j * Xv[c, s],
                        Yu[c, s] + 1j * Yv[c, s],
                        np.sqrt(var_xu) + 1j * np.sqrt(var_xv),
                        np.sqrt(var_yu) + 1j * np.sqrt(var_yv),
                    )
                lsmaj_ci[c, s] = 1.96 * np.real(sig1)
                lsmin_ci[c, s] = 1.96 * np.imag(sig1)
                g_ci[c, s] = 1.96 * np.real(sig2)
                theta_ci[c, s] = 1.96 * np.imag(sig2)

    if twodim:
        return lsmaj_ci, lsmin_ci, theta_ci, g_ci
    return a_ci, g_ci


def _confidence_one_series(
    B_s,
    m,
    xraw,
    Xu_s,
    Yu_s,
    Xv_s,
    Yv_s,
    cnstit,
    nNR,
    frq,
    *,
    tin_s,
    t_s,
    elor,
    equi,
    white,
    lsfrqosmp,
    nrlzn,
    twodim,
    infer,
    linci,
    xmod=None,
    bhb_inv=None,
    btb_inv=None,
    W=None,
):
    """Single-series wrapper around :func:`_confidence` (shared basis, optional row mask)."""
    from .utilities import Bunch

    if xmod is None:
        xmod = B_s @ m
        if not twodim:
            xmod = np.real(xmod)
    else:
        xmod = np.asarray(xmod)
        if not twodim:
            xmod = np.real(xmod)
    if W is None:
        W = np.ones(len(xraw), dtype=float)
    else:
        W = np.asarray(W, dtype=float).reshape(-1)
    e = W * (xraw - xmod)
    opt = Bunch(
        twodim=twodim,
        linci=linci,
        white=white,
        nrlzn=nrlzn,
        equi=equi,
        lsfrqosmp=lsfrqosmp,
        infer=infer,
        conf_int=True,
    )
    nR = len(cnstit.R) if infer else 0
    if twodim:
        Lsmaj, Lsmin, theta, g = ut_cs2cep(Xu_s, Yu_s, Xv_s, Yv_s)
        coef = Bunch(
            g=g,
            Lsmaj=Lsmaj,
            Lsmin=Lsmin,
            theta=theta,
            nNR=nNR,
            aux=Bunch(frq=np.asarray(frq, dtype=float)),
        )
        xvc, yvc = Xv_s, Yv_s
    else:
        A, _, _, g = ut_cs2cep(Xu_s, Yu_s)
        coef = Bunch(
            g=g,
            A=A,
            nNR=nNR,
            aux=Bunch(frq=np.asarray(frq, dtype=float)),
        )
        xvc, yvc = [], []

    if infer:
        _coef_append_inferred(coef, m, cnstit, nNR, nR, twodim)

    return _confidence(
        coef,
        cnstit,
        opt,
        t_s,
        e,
        tin_s,
        elor,
        xraw,
        xmod,
        W,
        m,
        B_s,
        Xu_s,
        Yu_s,
        xvc,
        yvc,
        bhb_inv=bhb_inv,
        btb_inv=btb_inv,
    )


def _mask_groups(cols, present):
    """Group column indices by identical finite-row masks."""
    groups = {}
    for s in cols:
        key = present[:, s].tobytes()
        groups.setdefault(key, []).append(s)
    return groups


def batch_mc_confidence(
    B,
    M,
    X,
    Xu,
    Yu,
    Xv,
    Yv,
    cnstit,
    nNR,
    frq,
    *,
    tin,
    t,
    elor,
    equi=True,
    white=False,
    lsfrqosmp=1,
    nrlzn=200,
    twodim=False,
    infer=False,
    cols,
    present,
    nm,
    bhb_inv_full=None,
    btb_inv_full=None,
    xmod=None,
    basis_mask=None,
):
    """Monte Carlo confidence intervals for many series (host MC via :func:`_confidence`).

      When ``B`` is *None*, pass ``bhb_inv_full``, ``btb_inv_full``, and ``xmod``
    (nt, nseries) for complete-row series to skip a full-basis D2H copy.
      When ``basis_mask`` is set, ``B`` is already ``B[mask]`` shared by every column
      in ``cols``.
    """
    Bfull = None if B is None else np.asarray(B, dtype=np.complex128)
    nt = present.shape[0]
    n_basis = (
        Bfull.shape[0]
        if Bfull is not None
        else int(basis_mask.sum()) if basis_mask is not None else nt
    )
    sliced = basis_mask is not None or (Bfull is not None and Bfull.shape[0] != nt)
    nc = _ci_nrows(nNR, cnstit, infer)
    s_total = M.shape[1]
    xmod = None if xmod is None else np.asarray(xmod)

    g_ci = np.full((nc, s_total), np.nan)
    if twodim:
        lsmaj_ci = g_ci.copy()
        lsmin_ci = g_ci.copy()
        theta_ci = g_ci.copy()
    else:
        a_ci = g_ci.copy()

    tin = np.asarray(tin)
    t = np.asarray(t)

    cols_arr = np.asarray(cols)
    xmod_map = None
    if xmod is not None and xmod.shape[1] != s_total:
        xmod_map = {int(s): i for i, s in enumerate(cols_arr)}

    def _xmod_col(s):
        if xmod is None:
            return None
        j = int(s) if xmod_map is None else xmod_map[int(s)]
        return xmod[:, j]

    def _run_one(s, rows, B_s, tin_s, t_s, xraw, xmod_s, bhb, btb):
        coef = _confidence_one_series(
            B_s,
            M[:, s],
            xraw,
            Xu[:, s],
            Yu[:, s],
            Xv[:, s] if twodim else None,
            Yv[:, s] if twodim else None,
            cnstit,
            nNR,
            frq,
            tin_s=tin_s,
            t_s=t_s,
            elor=elor,
            equi=equi,
            white=white,
            lsfrqosmp=lsfrqosmp,
            nrlzn=nrlzn,
            twodim=twodim,
            infer=infer,
            linci=False,
            xmod=xmod_s,
            bhb_inv=bhb,
            btb_inv=btb,
        )
        if twodim:
            lsmaj_ci[:, s] = coef.Lsmaj_ci[:nc]
            lsmin_ci[:, s] = coef.Lsmin_ci[:nc]
            theta_ci[:, s] = coef.theta_ci[:nc]
            g_ci[:, s] = coef.g_ci[:nc]
        else:
            a_ci[:, s] = coef.A_ci[:nc]
            g_ci[:, s] = coef.g_ci[:nc]

    if basis_mask is not None:
        rows = np.asarray(basis_mask, dtype=bool)
        B_s = Bfull
        tin_s = tin[rows] if tin.shape[0] == nt else tin
        t_s = t[rows] if t.shape[0] == nt else t
        if n_basis != len(tin_s):
            tin_s = tin
            t_s = t
        bhb = btb = None
        if bhb_inv_full is not None:
            bhb, btb = bhb_inv_full, btb_inv_full
        for s in cols:
            if int(rows.sum()) <= nm:
                continue
            xraw = X[rows, s]
            if not twodim:
                xraw = np.real(xraw).astype(float)
            xmod_s = _xmod_col(s)
            if B_s is None and (bhb is None or xmod_s is None):
                raise ValueError("masked MC CI needs B or device Gram/xmod")
            _run_one(s, rows, B_s, tin_s, t_s, xraw, xmod_s, bhb, btb)
        if twodim:
            return lsmaj_ci, lsmin_ci, theta_ci, g_ci
        return a_ci, g_ci

    for s in cols:
        rows = present[:, s]
        if int(rows.sum()) <= nm:
            continue
        use_pre = (
            rows.all()
            and bhb_inv_full is not None
            and btb_inv_full is not None
            and xmod is not None
            and (xmod_map is None or int(s) in xmod_map)
        )
        if use_pre:
            B_s = None
            tin_s = tin if tin.shape[0] == nt else tin
            t_s = t if t.shape[0] == nt else t
            xraw = X[:, s]
            if not twodim:
                xraw = np.real(xraw).astype(float)
            xmod_s = _xmod_col(s)
            bhb, btb = bhb_inv_full, btb_inv_full
        else:
            B_s = Bfull[rows] if not sliced else Bfull
            xraw = X[rows, s]
            if not twodim:
                xraw = np.real(xraw).astype(float)
            tin_s = tin[rows] if tin.shape[0] == nt else tin
            t_s = t[rows] if t.shape[0] == nt else t
            if sliced and B_s is not None and B_s.shape[0] != len(tin_s):
                tin_s = tin
                t_s = t
            xmod_s = None
            bhb = btb = None
        _run_one(s, rows, B_s, tin_s, t_s, xraw, xmod_s, bhb, btb)

    if twodim:
        return lsmaj_ci, lsmin_ci, theta_ci, g_ci
    return a_ci, g_ci


def batch_gappy_linear_confidence(
    B,
    M,
    X,
    Xu,
    Yu,
    Xv,
    Yv,
    cnstit,
    nNR,
    frq,
    *,
    tin,
    t,
    elor,
    equi=True,
    white=False,
    lsfrqosmp=1,
    twodim=False,
    infer=False,
    cols,
    present,
    nm,
    nrlzn=200,
    basis_mask=None,
    bhb_inv_full=None,
    btb_inv_full=None,
    xmod=None,
):
    """Linear CIs for gappy series (row-masked, matches :func:`_confidence` linear path).

    When every column in ``cols`` shares one mask, pass ``basis_mask`` and ``B``
    already equal to ``B[mask]``. Optional Gram inverses and ``xmod`` skip
    recomputing the masked basis on the host.
    """
    Bfull = None if B is None else np.asarray(B, dtype=np.complex128)
    nt = present.shape[0]
    sliced = basis_mask is not None or (Bfull is not None and Bfull.shape[0] != nt)
    nc = _ci_nrows(nNR, cnstit, infer)
    s_total = M.shape[1]
    xmod = None if xmod is None else np.asarray(xmod)

    g_ci = np.full((nc, s_total), np.nan)
    if twodim:
        lsmaj_ci = g_ci.copy()
        lsmin_ci = g_ci.copy()
        theta_ci = g_ci.copy()
    else:
        a_ci = g_ci.copy()

    tin = np.asarray(tin)
    t = np.asarray(t)

    cols_arr = np.asarray(cols)
    xmod_map = None
    if xmod is not None and xmod.shape[1] != s_total:
        xmod_map = {int(s): i for i, s in enumerate(cols_arr)}

    def _xmod_col(s):
        if xmod is None:
            return None
        j = int(s) if xmod_map is None else xmod_map[int(s)]
        return xmod[:, j]

    def _run_one(s, rows, B_s, tin_s, t_s, xraw, xmod_s, bhb, btb):
        coef = _confidence_one_series(
            B_s,
            M[:, s],
            xraw,
            Xu[:, s],
            Yu[:, s],
            Xv[:, s] if twodim else None,
            Yv[:, s] if twodim else None,
            cnstit,
            nNR,
            frq,
            tin_s=tin_s,
            t_s=t_s,
            elor=elor,
            equi=equi,
            white=white,
            lsfrqosmp=lsfrqosmp,
            nrlzn=nrlzn,
            twodim=twodim,
            infer=infer,
            linci=True,
            xmod=xmod_s,
            bhb_inv=bhb,
            btb_inv=btb,
        )
        if twodim:
            lsmaj_ci[:, s] = coef.Lsmaj_ci[:nc]
            lsmin_ci[:, s] = coef.Lsmin_ci[:nc]
            theta_ci[:, s] = coef.theta_ci[:nc]
            g_ci[:, s] = coef.g_ci[:nc]
        else:
            a_ci[:, s] = coef.A_ci[:nc]
            g_ci[:, s] = coef.g_ci[:nc]

    if basis_mask is not None:
        rows = np.asarray(basis_mask, dtype=bool)
        B_s = Bfull
        tin_s = tin[rows] if tin.shape[0] == nt else tin
        t_s = t[rows] if t.shape[0] == nt else t
        if B_s is not None and B_s.shape[0] != len(tin_s):
            tin_s = tin
            t_s = t
        bhb = bhb_inv_full
        btb = btb_inv_full
        for s in cols:
            if int(rows.sum()) <= nm:
                continue
            xraw = X[rows, s]
            if not twodim:
                xraw = np.real(xraw).astype(float)
            xmod_s = _xmod_col(s)
            if B_s is None and (bhb is None or xmod_s is None):
                raise ValueError("gappy linear CI needs B or precomputed Gram/xmod")
            _run_one(s, rows, B_s, tin_s, t_s, xraw, xmod_s, bhb, btb)
        if twodim:
            return lsmaj_ci, lsmin_ci, theta_ci, g_ci
        return a_ci, g_ci

    for s in cols:
        rows = present[:, s]
        if int(rows.sum()) <= nm:
            continue
        B_s = Bfull[rows] if not sliced else Bfull
        xraw = X[rows, s]
        if not twodim:
            xraw = np.real(xraw).astype(float)
        tin_s = tin[rows] if tin.shape[0] == nt else tin
        t_s = t[rows] if t.shape[0] == nt else t
        if sliced and B_s is not None and B_s.shape[0] != len(tin_s):
            tin_s = tin
            t_s = t
        _run_one(s, rows, B_s, tin_s, t_s, xraw, None, None, None)

    if twodim:
        return lsmaj_ci, lsmin_ci, theta_ci, g_ci
    return a_ci, g_ci


def ut_linci(X, Y, sigX, sigY):
    # UT_LINCI()
    # current ellipse parameter uncertainties from cosine/sine coefficient
    # uncertainties, by linearized relations w/ correlations presumed zero
    # inputs: (two-dim case complex, one-dim case real)
    # X = Xu + i*Xv
    # Y = Yu + i*Yv
    # for Xu =real(X) = u cosine coeff; Yu =real(Y) = u sine coeff
    # Xv =imag(X) = v cosine coeff; Yv =imag(Y) = v sine coeff
    # sigX = sigXu + i*sigXv
    # sigY = sigYu + i*sigYv
    # for sigXu =real(sigX) =stddev(Xu); sigYu =real(sigY) =stddev(Yu)
    # sigXv =imag(sigX) =stddev(Xv); sigYv =imag(sigY) =stddev(Yv)
    # outputs:
    # two-dim case, complex
    # sig1 = sig_Lsmaj +1i*sig_Lsmin [same units as inputs]
    # sig2 = sig_g + 1i*sig_theta [degrees]
    # one-dim case, real
    # sig1 = sig_A [same units as inputs]
    # sig2 = sig_g [degrees]
    # UTide v1p0 9/2011 d.codiga@gso.uri.edu
    # (adapted from errell.m of t_tide, Pawlowicz et al 2002)

    return _ut_linci_xp(np, X, Y, sigX, sigY, twodim=not np.isreal(X))
