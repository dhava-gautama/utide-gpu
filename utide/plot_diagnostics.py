"""
Optional diagnostic plots (matplotlib not required at import time).
"""

import numpy as np


def plot_diagnostics(
    t,
    obs,
    fit=None,
    residual=None,
    *,
    coef=None,
    epoch=None,
    ax=None,
    show_psd=False,
    fs_cph=None,
):
    """
    Simple observation / fit / residual time-series plot.

    Parameters
    ----------
    t, obs : array_like
        Time (days or datetime-like) and observed series.
    fit : array_like, optional
        Model fit; if omitted and *coef* is given, :func:`utide.reconstruct`
        is used.
    residual : array_like, optional
        Obs minus fit; computed when omitted.
    coef : optional
        Passed to :func:`utide.reconstruct` when *fit* is None.
    epoch : optional
        Epoch for datenum *t* (reconstruct).
    ax : matplotlib Axes, optional
        Axes to draw on; created when None.
    show_psd : bool
        If True and scipy is available, add a pre/post residual PSD panel.
    fs_cph : float, optional
        Sample rate in cycles per hour for PSD (inferred from *t* if omitted).

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError as err:
        raise ImportError(
            "plot_diagnostics requires matplotlib; install with 'pip install matplotlib'",
        ) from err

    t = np.atleast_1d(t)
    obs = np.asarray(obs, dtype=float).reshape(-1)
    if fit is None and coef is not None:
        from .predict_constants import predict_constants

        tide = predict_constants(t, coef, epoch=epoch, verbose=False)
        fit = tide.h if "h" in tide else tide.u
    if fit is None:
        raise ValueError("provide fit or coef")
    fit = np.asarray(fit, dtype=float).reshape(-1)
    if residual is None:
        residual = obs - fit

    if ax is None:
        nrows = 2 if show_psd else 1
        fig, axes = plt.subplots(nrows, 1, figsize=(8, 3 * nrows), layout="tight")
        if nrows == 1:
            axes = [axes]
        ax = axes[0]
    else:
        fig = ax.figure
        axes = [ax]

    ax.plot(t, obs, "k.", ms=2, label="obs")
    ax.plot(t, fit, "b-", lw=1, label="fit")
    ax.plot(t, residual, "r-", lw=0.8, alpha=0.7, label="residual")
    ax.legend(loc="upper right")
    ax.set_ylabel("value")
    ax.set_title("obs / fit / residual")

    if show_psd:
        try:
            from scipy import signal
        except ImportError as err:
            raise ImportError(
                "show_psd=True requires scipy",
            ) from err
        ax2 = axes[1] if len(axes) > 1 else fig.add_subplot(2, 1, 2)
        good = np.isfinite(obs) & np.isfinite(fit)
        if fs_cph is None and good.sum() > 2:
            dt_days = np.median(np.diff(t[good]))
            fs_cph = 1.0 / (dt_days * 24.0) if dt_days > 0 else 1.0
        if good.sum() > 4 and fs_cph:
            f0, p0 = signal.welch(obs[good], fs=fs_cph, nperseg=min(256, good.sum()))
            f1, p1 = signal.welch(
                residual[good],
                fs=fs_cph,
                nperseg=min(256, good.sum()),
            )
            ax2.semilogy(f0, p0, label="obs")
            ax2.semilogy(f1, p1, label="residual")
            ax2.set_xlabel("frequency (cph)")
            ax2.set_ylabel("PSD")
            ax2.legend()

    return fig
