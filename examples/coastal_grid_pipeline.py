"""Compact coastal-grid pipeline: solve_many → reconstruct → datums → form factor.

Builds a small synthetic coastal grid (4×4 stations), runs one batched
``solve_many``, predicts with ``reconstruct_many``, computes empirical datums via
``tidal_characteristics_many``, and classifies regimes with ``tidal_form_factor``.
All data are synthetic (no network). CPU by default (``gpu=False``).

Expected runtime: a few seconds on CPU for a 4×4 / ~60-day hourly field.

Usage::

    PYTHONPATH=. python examples/coastal_grid_pipeline.py --out /tmp/coastal_grid.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from utide import (
    reconstruct_many,
    solve_many,
    tidal_characteristics_many,
    tidal_form_factor,
)

EPOCH = "2000-01-01"
LAT = 42.0
CONSTIT = ["M2", "S2", "N2", "K1", "O1"]
CPH = {
    "M2": 1 / 12.4206,
    "S2": 1 / 12.0,
    "N2": 1 / 12.6583,
    "K1": 1 / 23.9345,
    "O1": 1 / 25.8193,
}


def synth_grid(ny=4, nx=4, days=60, seed=5):
    """Spatially varying amplitudes: M2 grows toward 'coast' (x), K1/O1 toward y."""
    rng = np.random.default_rng(seed)
    nt = int(days * 24)
    t = np.arange(nt, dtype=float) / 24.0
    yy, xx = np.meshgrid(np.linspace(0, 1, ny), np.linspace(0, 1, nx), indexing="ij")
    xx_r, yy_r = xx.ravel(), yy.ravel()
    nser = ny * nx

    amp = {
        "M2": 0.4 + 1.2 * xx_r,
        "S2": 0.15 + 0.35 * xx_r,
        "N2": 0.08 + 0.15 * xx_r,
        "K1": 0.15 + 0.55 * yy_r,  # more diurnal inland/north
        "O1": 0.10 + 0.40 * yy_r,
    }
    pha = {
        "M2": (20 + 80 * yy_r) % 360,
        "S2": (40 + 60 * yy_r) % 360,
        "N2": (10 + 50 * xx_r) % 360,
        "K1": (100 + 40 * xx_r) % 360,
        "O1": (90 + 30 * yy_r) % 360,
    }

    X = np.zeros((nt, nser))
    for name in CONSTIT:
        arg = 2 * np.pi * CPH[name] * 24.0 * t[:, None] - np.deg2rad(pha[name])[None, :]
        X += amp[name][None, :] * np.cos(arg)
    X += 0.03 * rng.standard_normal((nt, nser))
    return t, X, ny, nx


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="End-to-end coastal grid: solve_many + reconstruct + datums + form factor.",
    )
    ap.add_argument("--out", default="coastal_grid_pipeline.png", help="output PNG")
    ap.add_argument("--ny", type=int, default=4)
    ap.add_argument("--nx", type=int, default=4)
    ap.add_argument("--days", type=int, default=60)
    args = ap.parse_args(argv)
    out_png = Path(args.out)

    t, X, ny, nx = synth_grid(ny=args.ny, nx=args.nx, days=args.days)
    nser = ny * nx

    coef = solve_many(
        t,
        X,
        lat=LAT,
        constit=CONSTIT,
        epoch=EPOCH,
        method="ols",
        conf_int="none",
        trend=True,
        nodal=True,
        verbose=False,
        gpu=False,
    )
    H = reconstruct_many(t, coef, epoch=EPOCH, gpu=False, min_SNR=0, min_PE=0)
    H = np.asarray(H, dtype=float)

    datums = tidal_characteristics_many(t, H, epoch=EPOCH)
    F, regime = tidal_form_factor(coef, classify=True)

    m2 = list(coef.name).index("M2")
    A_m2 = np.asarray(coef.A[m2], dtype=float).reshape(ny, nx)
    F_map = np.asarray(F, dtype=float).reshape(ny, nx)
    # Map regime labels to integers for a discrete colorbar.
    labels_order = [
        "semidiurnal",
        "mixed (mainly semidiurnal)",
        "mixed (mainly diurnal)",
        "diurnal",
    ]
    regime_idx = np.array(
        [labels_order.index(str(r)) for r in np.asarray(regime)],
    ).reshape(
        ny,
        nx,
    )
    MHW = np.asarray(datums.MHW, dtype=float).reshape(ny, nx)
    MLW = np.asarray(datums.MLW, dtype=float).reshape(ny, nx)
    MTR = np.asarray(datums.MTR, dtype=float).reshape(ny, nx)

    print(f"stations={nser} ({ny}x{nx}); nt={len(t)}")
    print(f"M2 A: {A_m2.min():.3f} .. {A_m2.max():.3f} m")
    print(f"form factor F: {F_map.min():.3f} .. {F_map.max():.3f}")
    print(f"MTR: {np.nanmin(MTR):.3f} .. {np.nanmax(MTR):.3f} m")

    fig, axes = plt.subplots(2, 3, figsize=(11, 6.5), layout="tight")
    im0 = axes[0, 0].pcolormesh(A_m2, shading="auto")
    axes[0, 0].set_title("M2 amplitude (m)")
    fig.colorbar(im0, ax=axes[0, 0], fraction=0.046)

    im1 = axes[0, 1].pcolormesh(F_map, shading="auto", cmap="viridis")
    axes[0, 1].set_title("form factor F")
    fig.colorbar(im1, ax=axes[0, 1], fraction=0.046)

    im2 = axes[0, 2].pcolormesh(
        regime_idx,
        shading="auto",
        cmap=plt.get_cmap("tab10", len(labels_order)),
        vmin=-0.5,
        vmax=len(labels_order) - 0.5,
    )
    axes[0, 2].set_title("form-factor class")
    cbar = fig.colorbar(
        im2,
        ax=axes[0, 2],
        fraction=0.046,
        ticks=range(len(labels_order)),
    )
    cbar.ax.set_yticklabels([s.split("(")[0].strip() for s in labels_order], fontsize=8)

    im3 = axes[1, 0].pcolormesh(MHW, shading="auto")
    axes[1, 0].set_title("MHW (m)")
    fig.colorbar(im3, ax=axes[1, 0], fraction=0.046)

    im4 = axes[1, 1].pcolormesh(MLW, shading="auto")
    axes[1, 1].set_title("MLW (m)")
    fig.colorbar(im4, ax=axes[1, 1], fraction=0.046)

    im5 = axes[1, 2].pcolormesh(MTR, shading="auto")
    axes[1, 2].set_title("MTR (m)")
    fig.colorbar(im5, ax=axes[1, 2], fraction=0.046)

    for ax in axes.ravel():
        ax.set_xlabel("x")
        ax.set_ylabel("y")

    fig.suptitle(
        f"coastal grid pipeline: solve_many → reconstruct_many → datums ({ny}×{nx})",
    )
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"saved figure -> {out_png}")


if __name__ == "__main__":
    main()
