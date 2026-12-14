"""Monte Carlo CI cost vs GPU precision (WSL-friendly).

Always times ``solve(..., conf_int=\"MC\", MC_n=...)`` on CPU. If CuPy + a CUDA
device are available, also times GPU FP64 and GPU FP32 (``gpu_precision``) and
reports max |ΔA| vs the CPU reference. Missing CuPy/CUDA is skipped gracefully
(no crash on SSH/WSL without ``LD_LIBRARY_PATH``).

Guide
-----
- ``MC_n`` (default 200) sets the number of Monte Carlo realizations used for
  confidence intervals; smaller ``MC_n`` is faster and noisier.
- GPU MC still does least-squares on device then host CI draws; the big win for
  screening is ``gpu_precision=\"single\"`` on the solve itself.
- Prefer double for final numbers; use single for large-batch screening when a
  few digits of amplitude error are acceptable.

Expected runtime: ~10–40 s on CPU with default ``--mc-n 40`` (short record).

Usage::

    PYTHONPATH=. python examples/mc_precision_tradeoff.py --out /tmp/mc_tradeoff.png
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from utide import solve

EPOCH = "2000-01-01"
LAT = 45.0
CONSTIT = ["M2", "S2", "N2", "K1", "O1"]
CPH = [1 / 12.42, 1 / 12.0, 1 / 12.66, 1 / 23.93, 1 / 25.82]
AMP = [1.0, 0.4, 0.2, 0.35, 0.22]


def synth(nt_days=40, seed=3):
    rng = np.random.default_rng(seed)
    nt = int(nt_days * 24)
    t = np.arange(nt, dtype=float) / 24.0
    h = sum(
        a * np.cos(2 * np.pi * f * 24.0 * t + i * 0.4)
        for i, (a, f) in enumerate(zip(AMP, CPH, strict=True))
    )
    h = h + 0.02 * rng.standard_normal(nt)
    return t, h


def probe_gpu():
    """Return True only when CuPy imports and a CUDA device is usable."""
    try:
        import cupy  # noqa: F401
        import cupy.cuda.runtime as rt

        return int(rt.getDeviceCount()) > 0
    except Exception:
        return False


def run_solve(t, h, *, gpu, gpu_precision, mc_n):
    kw = {
        "lat": LAT,
        "constit": CONSTIT,
        "epoch": EPOCH,
        "method": "ols",
        "conf_int": "MC",
        "MC_n": mc_n,
        "trend": True,
        "nodal": True,
        "verbose": False,
        "gpu": gpu,
    }
    if gpu:
        kw["gpu_precision"] = gpu_precision
    t0 = time.perf_counter()
    coef = solve(t, h, **kw)
    dt = time.perf_counter() - t0
    return coef, dt


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Time MC confidence intervals on CPU vs optional GPU precision.",
    )
    ap.add_argument("--out", default="mc_precision_tradeoff.png", help="output PNG")
    ap.add_argument(
        "--mc-n",
        type=int,
        default=40,
        help="Monte Carlo realizations (default 40 for a quick demo; production default is 200)",
    )
    ap.add_argument(
        "--cpu-only",
        action="store_true",
        help="skip GPU timings even if CuPy is available",
    )
    args = ap.parse_args(argv)
    out_png = Path(args.out)

    t, h = synth()
    labels, times, dA = [], [], []

    print(f"MC_n={args.mc_n}; record={len(t)} hourly samples")
    coef_cpu, dt_cpu = run_solve(
        t,
        h,
        gpu=False,
        gpu_precision="double",
        mc_n=args.mc_n,
    )
    names = list(coef_cpu.name)
    A_cpu = {n: float(coef_cpu.A[i]) for i, n in enumerate(names)}
    labels.append("CPU")
    times.append(dt_cpu)
    dA.append(0.0)
    print(f"CPU  {dt_cpu:7.3f}s  max|dA|=0 (ref)")

    if not args.cpu_only and probe_gpu():
        for prec, label in (("double", "GPU FP64"), ("single", "GPU FP32")):
            coef_g, dt_g = run_solve(
                t,
                h,
                gpu=True,
                gpu_precision=prec,
                mc_n=args.mc_n,
            )
            A_g = {
                n: float(coef_g.A[list(coef_g.name).index(n)])
                for n in names
                if n in list(coef_g.name)
            }
            md = max(abs(A_g[n] - A_cpu[n]) for n in A_cpu if n in A_g)
            labels.append(label)
            times.append(dt_g)
            dA.append(md)
            print(f"{label:8s} {dt_g:7.3f}s  max|dA|={md:.3e}")
    else:
        print("GPU skipped (no usable CuPy/CUDA or --cpu-only)")

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout="tight")
    x = np.arange(len(labels))
    axes[0].bar(x, times, color=["#4c72b0", "#55a868", "#c44e52"][: len(labels)])
    axes[0].set_xticks(x, labels)
    axes[0].set_ylabel("wall time (s)")
    axes[0].set_title(f"solve conf_int=MC, MC_n={args.mc_n}")

    axes[1].axis("off")
    rows = [["backend", "time (s)", "max |ΔA| vs CPU"]]
    for lab, tt, da in zip(labels, times, dA, strict=True):
        rows.append([lab, f"{tt:.3f}", f"{da:.3e}"])
    table = axes[1].table(
        cellText=rows[1:],
        colLabels=rows[0],
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.1, 1.4)
    axes[1].set_title("timing + amplitude delta")

    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"saved figure -> {out_png}")


if __name__ == "__main__":
    main()
