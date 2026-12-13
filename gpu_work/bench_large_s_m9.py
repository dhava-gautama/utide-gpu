"""M9 large-S GPU benchmarks (1 warmup + 8 reps, p50/p95, cuda sync)."""

import gc
import sys
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore")

CONSTIT = ["M2", "S2", "N2", "K1", "O1"]
EPOCH = "2000-01-01"
LAT = 45.0
NT_1Y = 8760
REPS = 8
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
    fr = [1 / 12.42, 1 / 12.0, 1 / 12.66, 1 / 23.93, 1 / 25.82]
    base = sum(np.cos(2 * np.pi * f * 24 * t + i * 0.7) for i, f in enumerate(fr))
    X = rng.uniform(0.5, 1.5, S)[None, :] * base[:, None] + 0.05 * rng.standard_normal(
        (nt, S),
    )
    return t, X


def cleanup():
    gc.collect()
    try:
        import cupy as cp

        cp.get_default_memory_pool().free_all_blocks()
        cp.cuda.Device().synchronize()
    except Exception:
        pass


def sync_gpu():
    try:
        import cupy as cp

        cp.cuda.Device().synchronize()
    except Exception:
        pass


def timed(fn, n_warm=1, n_rep=REPS):
    for _ in range(n_warm):
        fn()
        sync_gpu()
        cleanup()
    times = []
    for _ in range(n_rep):
        t0 = time.perf_counter()
        fn()
        sync_gpu()
        times.append(time.perf_counter() - t0)
        cleanup()
    times = np.array(times)
    return float(np.percentile(times, 50)), float(np.percentile(times, 95)), times


def max_dA(coef_a, coef_b, names):
    """Max |dA| by constituent name."""
    na = {n: i for i, n in enumerate(coef_a.name)}
    nb = {n: i for i, n in enumerate(coef_b.name)}
    d = 0.0
    for n in na:
        if n in nb:
            d = max(d, float(np.max(np.abs(coef_a.A[na[n]] - coef_b.A[nb[n]]))))
    return d


def bench_solve_many(S, gpu, gpu_precision="double", chunk_size=None):
    t, X = synth(NT_1Y, S)
    from utide import solve_many

    def run():
        solve_many(
            t,
            X,
            gpu=gpu,
            gpu_precision=gpu_precision,
            chunk_size=chunk_size,
            **KW,
        )

    try:
        p50, p95, _ = timed(run)
        return p50, p95, None
    except Exception as e:
        return None, None, str(e)


def main():
    import cupy as cp

    ndev = cp.cuda.runtime.getDeviceCount()
    if ndev != 1:
        print(f"STOP: getDeviceCount()={ndev}, expected 1", file=sys.stderr)
        sys.exit(1)

    from utide import solve, solve_many

    rows = []

    # --- CPU loop S=32 ---
    t32, X32 = synth(NT_1Y, 32)

    def loop32():
        for k in range(32):
            solve(t32, X32[:, k], gpu=False, **KW)

    p50_loop32, p95_loop32, _ = timed(loop32)
    per_series_loop = p50_loop32 / 32.0
    rows.append(
        (
            "CPU loop solve",
            32,
            "FP64",
            p50_loop32,
            p95_loop32,
            32 / p50_loop32,
            1.0,
            "",
        ),
    )

    # optional CPU solve_many S=256
    p50_cpu256, p95_cpu256, err = bench_solve_many(256, gpu=False)
    if p50_cpu256 is not None:
        rows.append(
            (
                "CPU solve_many",
                256,
                "FP64",
                p50_cpu256,
                p95_cpu256,
                256 / p50_cpu256,
                (256 * per_series_loop) / p50_cpu256,
                "",
            ),
        )

    def speedup_vs_loop(S, p50_sm):
        extrap = S * per_series_loop
        return extrap / p50_sm if p50_sm else float("nan")

    # GPU FP64 sizes
    for S in (256, 1024, 4096):
        chunk = None
        p50, p95, err = bench_solve_many(S, gpu=True, gpu_precision="double")
        note = ""
        if err and "out of memory" in err.lower():
            chunk = max(256, S // 4)
            while chunk >= 64:
                p50, p95, err2 = bench_solve_many(
                    S,
                    gpu=True,
                    gpu_precision="double",
                    chunk_size=chunk,
                )
                if p50 is not None:
                    note = f"chunk={chunk}"
                    break
                chunk //= 2
            if p50 is None:
                note = f"FAIL: {err}"
        elif err:
            note = f"FAIL: {err}"
        if p50 is not None:
            rows.append(
                (
                    "GPU solve_many",
                    S,
                    "FP64",
                    p50,
                    p95,
                    S / p50,
                    speedup_vs_loop(S, p50),
                    note,
                ),
            )

    # Accuracy FP64 GPU vs CPU solve_many S=32
    t_a, X_a = synth(NT_1Y, 32, seed=99)
    cpu_c = solve_many(t_a, X_a, gpu=False, **KW)
    gpu_c = solve_many(t_a, X_a, gpu=True, gpu_precision="double", **KW)
    dA = max_dA(gpu_c, cpu_c, CONSTIT)
    print(f"Accuracy max|dA| GPU FP64 vs CPU solve_many S=32: {dA:.3e}")

    # GPU FP32
    for S in (1024, 4096, 8192, 10000):
        p50, p95, err = bench_solve_many(S, gpu=True, gpu_precision="single")
        note = ""
        if err:
            if "out of memory" in err.lower():
                chunk = max(512, S // 4)
                p50, p95, err2 = None, None, err
                while chunk >= 128:
                    p50, p95, err2 = bench_solve_many(
                        S,
                        gpu=True,
                        gpu_precision="single",
                        chunk_size=chunk,
                    )
                    if p50 is not None:
                        note = f"chunk={chunk}"
                        break
                    chunk //= 2
                if p50 is None:
                    if S >= 8192:
                        note = "SKIP OOM"
                        continue
                    note = f"FAIL: {err}"
                    continue
            else:
                if S >= 8192:
                    continue
                note = f"FAIL: {err}"
                continue
        rows.append(
            (
                "GPU solve_many",
                S,
                "FP32",
                p50,
                p95,
                S / p50,
                speedup_vs_loop(S, p50),
                note,
            ),
        )

    # Single-series 10y hourly
    NT_10Y = 87600
    t10, X10 = synth(NT_10Y, 1)

    def solve_cpu_10y():
        solve(t10, X10[:, 0], gpu=False, **KW)

    def solve_gpu_10y():
        solve(t10, X10[:, 0], gpu=True, gpu_precision="double", **KW)

    p50_sc, p95_sc, _ = timed(solve_cpu_10y)
    p50_sg, p95_sg, _ = timed(solve_gpu_10y)
    lat_ratio = p50_sc / p50_sg
    rows.append(
        (
            "solve 10y×1",
            1,
            "FP64",
            f"cpu {p50_sc:.3f} gpu {p50_sg:.3f}",
            f"p95 cpu {p95_sc:.3f} gpu {p95_sg:.3f}",
            lat_ratio,
            lat_ratio,
            "latency speedup cpu/gpu p50",
        ),
    )

    print(
        "\n| Case | S | prec | p50 [s] | p95 [s] | throughput [series/s] | vs loop | note |",
    )
    print(
        "|------|--:|------|--------:|--------:|----------------------:|--------:|------|",
    )
    for r in rows:
        case, S, prec, p50, p95, thr, sp, note = r
        if isinstance(p50, str):
            print(
                f"| {case} | {S} | {prec} | {p50} | {p95} | {thr:.1f}× | {sp:.1f}× | {note} |",
            )
        else:
            print(
                f"| {case} | {S} | {prec} | {p50:.4f} | {p95:.4f} | {thr:.1f} | {sp:.1f}× | {note} |",
            )

    # Targets
    best_thr = max(r[5] for r in rows if isinstance(r[5], (int, float)) and r[5] > 10)
    thr_str = "MET" if best_thr >= 300 else "NOT MET"
    lat_str = (
        "MET" if lat_ratio >= 500 else ("PARTIAL" if lat_ratio >= 100 else "NOT MET")
    )
    if lat_ratio > 1500:
        lat_str = "EXCEEDS upper bound (>1500×)"

    print(f"\nBest batched throughput (series/s): {best_thr:.1f}")
    print(
        f"300–1000× throughput target (vs loop extrapolation): {thr_str} (best speedup vs loop: {max(r[6] for r in rows if isinstance(r[6], (int, float))):.1f}×)",
    )
    print(
        f"500–1500× latency target (10y solve cpu/gpu p50): {lat_str} ({lat_ratio:.1f}×)",
    )
    print(f"Loop per-series p50: {per_series_loop * 1000:.2f} ms")


if __name__ == "__main__":
    main()
