"""Predict tides from published-like harmonic constants (t_xtide spirit).

No observational ``solve``: hardcoded A/g constants drive ``astron``, ``vuf``,
and ``predict_constants``. Synthetic times only (no network).

Expected runtime: under a second on CPU.

Usage::

    PYTHONPATH=. python examples/predict_constants_xtide.py --out /tmp/predict_xtide.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from utide import astron, predict_constants, vuf

EPOCH = "2000-01-01"
LAT = 37.8

# Published-like harmonic constants (illustrative coastal station; metres / deg).
CONST = {
    "name": ["M2", "S2", "N2", "K1", "O1", "P1", "K2", "Q1"],
    "A": np.array([0.58, 0.14, 0.12, 0.37, 0.23, 0.12, 0.04, 0.04]),
    "g": np.array([145.0, 170.0, 125.0, 220.0, 205.0, 218.0, 165.0, 195.0]),
    "mean": 0.0,
}


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Predict tide from hardcoded A/g constants (no prior solve).",
    )
    ap.add_argument(
        "--out",
        default="predict_constants_xtide.png",
        help="output PNG path",
    )
    args = ap.parse_args(argv)
    out_png = Path(args.out)

    # 14 days hourly, days since EPOCH (python datenum convention via epoch=).
    nt = 14 * 24
    t = np.arange(nt, dtype=float) / 24.0
    tref = float(np.mean(t))

    # Standalone astronomy / nodal factors (t_astron / t_vuf spirit).
    # astron expects Julian dates; map datenum days-since-epoch to a JD slice.
    jd0 = 2451544.5  # J2000 ≈ 2000-01-01.0
    astro, ader = astron(jd0 + t[:3])
    print(
        f"astron(jd0..): shape {np.asarray(astro).shape}, ader {np.asarray(ader).shape}",
    )

    nodal = vuf(t, CONST["name"], lat=LAT, tref=tref, nodal=True, phase="Greenwich")
    print(
        f"vuf: f mean(M2)={float(np.mean(nodal.f[:, 0])):.4f}, "
        f"u/v finite={np.all(np.isfinite(nodal.u))}/{np.all(np.isfinite(nodal.v))}",
    )

    tide = predict_constants(
        t,
        CONST,
        lat=LAT,
        epoch=EPOCH,
        tref=tref,
        nodal=True,
        phase="Greenwich",
        trend=False,
        verbose=False,
    )
    h = np.asarray(tide.h, dtype=float)

    fig, ax = plt.subplots(figsize=(9, 3.5), layout="tight")
    ax.plot(t, h, "b-", lw=1.0)
    ax.set_xlabel(f"days since {EPOCH}")
    ax.set_ylabel("elevation (m)")
    ax.set_title(
        f"predict_constants from published-like A/g (lat={LAT}°N; no observational solve)",
    )
    fig.savefig(out_png, dpi=120)
    plt.close(fig)
    print(f"saved figure -> {out_png}")
    print(f"prediction range: {h.min():.3f} .. {h.max():.3f} m")


if __name__ == "__main__":
    main()
