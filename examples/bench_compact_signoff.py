"""Compact GPU sign-off: p50/p95/p99 (1 warmup + 5 reps, CUDA sync).

Hardware target: NVIDIA RTX 4060 / WSL2.
Cases: 1y hourly single solve CPU vs GPU FP64; solve_many S=256 GPU FP64
and S=10000 GPU FP32 (or nearest safe S).
"""

from __future__ import annotations

import gc
import sys
import time

import numpy as np

CONSTIT = ["M2", "S2", "N2", "K2", "K1", "O1", "P1", "Q1"]
EPOCH = "2000-01-01"
LAT = 45.0
NT = 8760
N_WARM = 1
N_REP = 5
KW = {
    "lat": LAT,
    "constit": CONSTIT,
    "trend": True,
    "nodal": True,
    "epoch": EPOCH,
    "conf_int": "none",
    "verbose": False,
}


def synth(nt, S, seed=7):
    rng = np.random.default_rng(seed)
    t = np.arange(nt, dtype=np.float64) / 24.0
    fr = [
        1 / 12.42,
        1 / 12.0,
        1 / 12.66,
        1 / 11.97,
        1 / 23.93,
        1 / 25.82,
        1 / 24.07,
        1 / 26.87,
    ]
    base = sum(np.cos(2 * np.pi * f * 24 * t + i * 0.7) for i, f in enumerate(fr))
    X = rng.uniform(0.5, 1.5, S)[None, :] * base[:, None] + 0.05 * rng.standard_normal(
        (nt, S),
    )
    return t, X


def sync():
    try:
        import cupy as cp

        cp.cuda.Device().synchronize()
    except Exception:
        pass


def cleanup():
    gc.collect()
    try:
        import cupy as cp

        cp.get_default_memory_pool().free_all_blocks()
        sync()
    except Exception:
        pass


def timed(fn, label=""):
    print(f"  timing {label} warm={N_WARM} reps={N_REP} ...", flush=True)
    for _ in range(N_WARM):
        fn()
        sync()
        cleanup()
    times = []
    for i in range(N_REP):
        t0 = time.perf_counter()
        fn()
        sync()
        dt = time.perf_counter() - t0
        times.append(dt)
        print(f"    rep {i + 1}/{N_REP}: {dt:.4f}s", flush=True)
        cleanup()
    a = np.asarray(times, dtype=float)
    return {
        "p50": float(np.percentile(a, 50)),
        "p95": float(np.percentile(a, 95)),
        "p99": float(np.percentile(a, 99)),
        "times": times,
    }


def main():
    import cupy as cp

    ndev = cp.cuda.runtime.getDeviceCount()
    if ndev != 1:
        print(f"STOP: getDeviceCount()={ndev}, expected 1", file=sys.stderr)
        sys.exit(1)

    from utide import solve, solve_many

    print("hardware: NVIDIA RTX 4060 / WSL2")
    print(f"constit={CONSTIT} nt={NT} warm={N_WARM} reps={N_REP}", flush=True)

    # (a) 1y hourly single solve CPU vs GPU FP64
    t1, X1 = synth(NT, 1)
    h1 = X1[:, 0]

    def cpu_one():
        solve(t1, h1, gpu=False, **KW)

    def gpu_one():
        solve(t1, h1, gpu=True, gpu_precision="double", **KW)

    print("CASE A: single solve 1y hourly", flush=True)
    r_cpu = timed(cpu_one, "CPU FP64")
    r_gpu = timed(gpu_one, "GPU FP64")
    print(
        f"  CPU FP64     p50={r_cpu['p50']:.4f}s p95={r_cpu['p95']:.4f}s "
        f"p99={r_cpu['p99']:.4f}s times={r_cpu['times']}",
        flush=True,
    )
    print(
        f"  GPU FP64     p50={r_gpu['p50']:.4f}s p95={r_gpu['p95']:.4f}s "
        f"p99={r_gpu['p99']:.4f}s times={r_gpu['times']}",
        flush=True,
    )
    print(f"  speedup      {r_cpu['p50'] / r_gpu['p50']:.2f}x (p50)", flush=True)

    # (b1) solve_many S=256 GPU FP64
    t256, X256 = synth(NT, 256)

    def many256():
        solve_many(t256, X256, gpu=True, gpu_precision="double", **KW)

    print("CASE B1: solve_many S=256 GPU FP64", flush=True)
    r256 = timed(many256, "S=256 FP64")
    thr256 = 256 / r256["p50"]
    print(
        f"  GPU FP64     p50={r256['p50']:.4f}s p95={r256['p95']:.4f}s "
        f"p99={r256['p99']:.4f}s thr={thr256:.0f} series/s",
        flush=True,
    )

    # (b2) solve_many S=10000 GPU FP32 (or nearest safe)
    S_try = 10000
    r10k = None
    while S_try >= 1024:
        cleanup()
        tS, XS = synth(NT, S_try)

        def manyS(t=tS, X=XS):
            solve_many(t, X, gpu=True, gpu_precision="single", **KW)

        print(f"CASE B2 probe S={S_try} GPU FP32 smoke...", flush=True)
        try:
            manyS()
            sync()
            cleanup()
            print(f"CASE B2: solve_many S={S_try} GPU FP32", flush=True)
            r10k = timed(manyS, f"S={S_try} FP32")
            thr = S_try / r10k["p50"]
            print(
                f"  GPU FP32     p50={r10k['p50']:.4f}s p95={r10k['p95']:.4f}s "
                f"p99={r10k['p99']:.4f}s thr={thr:.0f} series/s",
                flush=True,
            )
            break
        except Exception as e:
            print(f"  S={S_try} failed: {e}; trying smaller", flush=True)
            S_try //= 2

    if r10k is None:
        print("CASE B2 FAILED", flush=True)

    # CPU loop reference (S=8 only — keep short)
    t8, X8 = synth(NT, 8)

    def loop8():
        for i in range(8):
            solve(t8, X8[:, i], gpu=False, **KW)

    print("REF: CPU loop S=8", flush=True)
    r_loop = timed(loop8, "CPU loop S=8")
    per = r_loop["p50"] / 8
    print(
        f"  CPU loop     p50={r_loop['p50']:.4f}s ({per * 1000:.1f} ms/series, {1 / per:.1f} series/s)",
        flush=True,
    )
    print(
        f"  est S=256 loop {per * 256:.2f}s -> GPU256 speedup {per * 256 / r256['p50']:.0f}x",
        flush=True,
    )
    if r10k is not None:
        print(
            f"  est S={S_try} loop {per * S_try:.1f}s -> GPU{S_try} speedup {per * S_try / r10k['p50']:.0f}x",
            flush=True,
        )
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
