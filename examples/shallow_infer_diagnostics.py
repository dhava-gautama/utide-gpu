"""Short-record shallow + infer workflow with diagnostics.

Synthesizes ~25 days of hourly water level with major tides plus M4/MS4/M6,
fits with ``shallow=`` and a stock ``make_infer_config(preset=...)`` table for
K1/P1 and S2/K2, reconstructs with ``min_SNR``, prints ``summary()``, writes a
``to_text`` report next to ``--out``, and saves a 4-panel diagnostic PNG.

Expected runtime: a few seconds on CPU (no network).

Usage::

    PYTHONPATH=. python examples/shallow_infer_diagnostics.py --out /tmp/shallow_infer.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

from utide import (
    make_infer_config,
    reconstruct,
    solve,
    summary,
    to_text,
)

EPOCH = "2000-01-01"
LAT = 41.5
NT_DAYS = 25
CONSTIT = ["M2", "S2", "N2", "K1", "O1"]
SHALLOW = ["M4", "MS4", "M6"]
# Approximate cph for synthesis (not UTide table freqs).
CPH = {
    "M2": 1 / 12.4206,
    "S2": 1 / 12.0,
    "N2": 1 / 12.6583,
    "K1": 1 / 23.9345,
    "O1": 1 / 25.8193,
    "M4": 2 / 12.4206,
    "MS4": 1 / 12.4206 + 1 / 12.0,
    "M6": 3 / 12.4206,
}
AMP = {
    "M2": 1.10,
    "S2": 0.35,
    "N2": 0.22,
    "K1": 0.28,
    "O1": 0.18,
    "M4": 0.12,
    "MS4": 0.06,
    "M6": 0.04,
}
PHA = {
    "M2": 40.0,
    "S2": 70.0,
    "N2": 20.0,
    "K1": 110.0,
    "O1": 95.0,
    "M4": 80.0,
    "MS4": 55.0,
    "M6": 130.0,
}


def synth(nt_days=NT_DAYS, seed=11):
    """Hourly synthetic elevation with shallow overtides + noise."""
    rng = np.random.default_rng(seed)
    nt = int(nt_days * 24)
    t = np.arange(nt, dtype=float) / 24.0
    h = np.zeros(nt)
    for name, cph in CPH.items():
        arg = 2 * np.pi * cph * 24.0 * t - np.deg2rad(PHA[name])
        h += AMP[name] * np.cos(arg)
    h += 0.04 * rng.standard_normal(nt)
    return t, h


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Short-record shallow+infer solve with 4-panel diagnostics PNG.",
    )
    ap.add_argument(
        "--out",
        default="shallow_infer_diagnostics.png",
        help="output PNG path (a .txt report is written beside it)",
    )
    args = ap.parse_args(argv)
    out_png = Path(args.out)
    out_txt = out_png.with_suffix(".txt")

    t, h = synth()
    infer = make_infer_config(preset="ttide_demo")  # P1←K1, K2←S2

    coef = solve(
        t,
        h,
        lat=LAT,
        constit=CONSTIT,
        shallow=SHALLOW,
        infer=infer,
        epoch=EPOCH,
        method="ols",
        conf_int="linear",
        trend=True,
        nodal=True,
        verbose=False,
    )
    tide = reconstruct(t, coef, epoch=EPOCH, min_SNR=2, verbose=False)
    fit = np.asarray(tide.h, dtype=float)
    resid = h - fit

    print(summary(coef, print=False))
    to_text(coef, path=out_txt)
    print(f"wrote report -> {out_txt}")

    # Four panels: obs, fit, residual, pre/post-tide PSD.
    # (plot_diagnostics overlays obs/fit/resid in one axis, so custom layout.)
    fs_cph = 1.0  # hourly
    nperseg = min(256, len(h))
    f0, p0 = signal.welch(h, fs=fs_cph, nperseg=nperseg)
    f1, p1 = signal.welch(resid, fs=fs_cph, nperseg=nperseg)

    fig, axes = plt.subplots(4, 1, figsize=(9, 10), layout="tight", sharex=False)
    axes[0].plot(t, h, "k-", lw=0.8)
    axes[0].set_ylabel("obs (m)")
    axes[0].set_title(f"obs ({NT_DAYS} d hourly; shallow={SHALLOW}; infer=ttide_demo)")

    axes[1].plot(t, fit, "b-", lw=0.9)
    axes[1].set_ylabel("tidal fit (m)")
    axes[1].set_title("reconstruct(..., min_SNR=2)")

    axes[2].plot(t, resid, "r-", lw=0.8)
    axes[2].set_ylabel("residual (m)")
    axes[2].set_xlabel("time (days since epoch)")

    axes[3].semilogy(f0, p0, label="obs (pre-tide)")
    axes[3].semilogy(f1, p1, label="residual (post-tide)")
    axes[3].set_xlabel("frequency (cph)")
    axes[3].set_ylabel("PSD")
    axes[3].legend(loc="upper right")
    axes[3].set_title("Welch PSD")

    fig.savefig(out_png, dpi=120)
    plt.close(fig)
    print(f"saved figure -> {out_png}")


if __name__ == "__main__":
    main()
