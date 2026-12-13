"""One-off stage profiler for single-series solve(gpu=True) on WSL."""

import gc
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore")

CONSTIT = ["M2", "S2", "N2", "K2", "K1", "O1", "P1", "Q1"]
EPOCH = "2000-01-01"
LAT = 45.0
LOR = 24.0
KW = {
    "constit": CONSTIT,
    "trend": True,
    "nodal": True,
    "epoch": EPOCH,
    "conf_int": "none",
    "verbose": False,
    "method": "ols",
    "gpu_precision": "double",
}


def synth(nt, seed=7):
    rng = np.random.default_rng(seed)
    t = np.arange(nt, dtype=np.float64) / 24.0
    fr = [1 / 12.42, 1 / 12.0, 1 / 12.66, 1 / 12.37, 1 / 23.93, 1 / 25.82]
    y = sum(np.cos(2 * np.pi * f * 24 * t + i * 0.7) for i, f in enumerate(fr))
    y += 0.05 * rng.standard_normal(nt)
    return t, y


def sync_gpu():
    import cupy as cp

    cp.cuda.Device().synchronize()


def ms(t0):
    return (time.perf_counter() - t0) * 1000.0


def warmup_gpu(nt, gpu=True):
    """JIT + allocator warmup so stage timers exclude first-kernel compile."""
    import utide

    t, u = synth(nt)
    utide.solve(t, u, lat=LAT, **{**KW, "gpu": gpu})
    if gpu:
        sync_gpu()


def profile_stages(nt, gpu=True):
    """Instrument _solv1-equivalent stages (mirror _solve._solv1)."""
    import utide._solve as solve_mod
    from utide._backend import asnumpy, get_xp
    from utide._harmonics_xp import gpu_supported, ut_E_xp
    from utide.constituent_selection import ut_cnstitsel
    from utide.diagnostics import _PE, _SNR, ut_diagn
    from utide.ellipse_params import ut_cs2cep
    from utide.harmonics import ut_E

    t, u = synth(nt)
    vin = None
    t0 = time.perf_counter()
    compat_opts = solve_mod._process_opts({**KW, "gpu": gpu}, is_2D=False)
    packed = solve_mod._slvinit(t, u, vin, LAT, **compat_opts)
    host_init_ms = ms(t0)
    tin, t_arr, u_arr, v_arr, tref, lor, elor, opt = packed

    stages = {}

    t0 = time.perf_counter()
    cnstit, coef = ut_cnstitsel(
        tref,
        opt["rmin"] / (24 * lor),
        opt["cnstit"],
        opt["infer"],
        shallow=opt.newopts.shallow,
    )
    stages["host_init_norm_slvinit"] = host_init_ms
    stages["cnstitsel_host"] = ms(t0)

    ngflgs = [opt["nodsatlint"], opt["nodsatnone"], opt["gwchlint"], opt["gwchnone"]]
    E_args = (LAT, ngflgs, opt.prefilt)
    want_gpu = bool(opt.newopts.gpu)
    use_gpu = want_gpu and gpu_supported(ngflgs)
    xp = get_xp(use_gpu)
    gpu_single = use_gpu and opt.newopts.gpu_precision == "single"

    t0 = time.perf_counter()
    if use_gpu:
        t_dev = xp.asarray(t_arr)
        E = ut_E_xp(
            xp,
            t_dev,
            tref,
            cnstit.NR.frq,
            cnstit.NR.lind,
            LAT,
            ngflgs,
            precision="single" if gpu_single else "double",
        )
    else:
        E = ut_E(t_arr, tref, cnstit.NR.frq, cnstit.NR.lind, *E_args)
    if use_gpu:
        sync_gpu()
    stages["ut_E_xp_or_ut_E"] = ms(t0)

    t0 = time.perf_counter()
    trend_col = None
    if not opt["notrend"]:
        trend_col = xp.asarray((t_arr - tref) / lor, dtype=E.real.dtype)
    xraw = u_arr
    xraw_solve = xp.asarray(xraw, dtype=E.dtype) if use_gpu else xraw
    m = solve_mod._complete_ols_from_E(
        xp,
        E,
        xraw_solve,
        trend_col=trend_col,
        include_mean=True,
        use_ne=True,
    )
    if use_gpu:
        sync_gpu()
    stages["from_E_gram_ne"] = ms(t0)
    stages["lstsq"] = stages["from_E_gram_ne"]
    stages["basis_hstack"] = 0.0
    stages["gram_rhs"] = stages["from_E_gram_ne"]
    stages["solve_nm"] = 0.0
    stages["asnumpy_B"] = 0.0

    t0 = time.perf_counter()
    m = asnumpy(m)
    if use_gpu:
        sync_gpu()
    stages["asnumpy_m"] = ms(t0)

    t0 = time.perf_counter()
    _nI, nR, nNR = coef.nI, coef.nR, coef.nNR
    ap = np.hstack((m[:nNR], m[2 * nNR : 2 * nNR + nR]))
    i0 = 2 * nNR + nR
    am = np.hstack((m[nNR : 2 * nNR], m[i0 : i0 + nR]))
    Xu = np.real(ap + am)
    Yu = -np.imag(ap - am)
    if not opt["twodim"]:
        coef["A"], _, _, coef["g"] = ut_cs2cep(Xu, Yu)
    if opt["notrend"]:
        coef["mean"] = np.real(m[-1])
    else:
        coef["mean"] = np.real(m[-2])
        coef["slope"] = np.real(m[-1]) / lor
    if not opt["nodiagn"]:
        coef = ut_diagn(coef)
        coef["PE"] = _PE(coef)
        coef["SNR"] = _SNR(coef)
    coef = solve_mod._reorder(coef, opt)
    stages["host_post_ellipse_reorder"] = ms(t0)

    stages["use_gpu"] = float(use_gpu)
    stages["B_bytes"] = 0.0
    return stages


def time_ut_E_only(nt, gpu, reps=3):
    from utide._backend import get_xp
    from utide._harmonics_xp import ut_E_xp
    from utide.constituent_selection import ut_cnstitsel
    from utide.harmonics import ut_E

    t = np.arange(nt, dtype=np.float64) / 24.0
    tref = 0.0
    cnstit, _ = ut_cnstitsel(tref, 1.0 / (24 * 24), CONSTIT, None, shallow=None)
    ngflgs = [0, 0, 0, 0]
    lat = LAT

    if gpu:
        xp = get_xp(True)
        t_dev = xp.asarray(t)
        for _ in range(1):
            ut_E_xp(
                xp,
                t_dev,
                tref,
                cnstit.NR.frq,
                cnstit.NR.lind,
                lat,
                ngflgs,
                precision="double",
            )
            sync_gpu()
        times = []
        for _ in range(reps):
            t0 = time.perf_counter()
            ut_E_xp(
                xp,
                t_dev,
                tref,
                cnstit.NR.frq,
                cnstit.NR.lind,
                lat,
                ngflgs,
                precision="double",
            )
            sync_gpu()
            times.append(ms(t0))
    else:
        for _ in range(1):
            ut_E(t, tref, cnstit.NR.frq, cnstit.NR.lind, lat, ngflgs, None)
        times = []
        for _ in range(reps):
            t0 = time.perf_counter()
            ut_E(t, tref, cnstit.NR.frq, cnstit.NR.lind, lat, ngflgs, None)
            times.append(ms(t0))
    return float(np.median(times))


def time_full_solve(nt, gpu, reps=8):
    import utide

    t, u = synth(nt)
    for _ in range(1):
        utide.solve(t, u, lat=LAT, **{**KW, "gpu": gpu})
        if gpu:
            sync_gpu()
    times = []
    for _ in range(reps):
        gc.collect()
        if gpu:
            import cupy as cp

            cp.get_default_memory_pool().free_all_blocks()
        t0 = time.perf_counter()
        utide.solve(t, u, lat=LAT, **{**KW, "gpu": gpu})
        if gpu:
            sync_gpu()
        times.append(ms(t0))
    return float(np.percentile(times, 50)), float(np.percentile(times, 95))


def print_table(nt_label, stages_gpu, stages_cpu=None):
    keys = [
        "host_init_norm_slvinit",
        "cnstitsel_host",
        "ut_E_xp_or_ut_E",
        "basis_hstack",
        "from_E_gram_ne",
        "gram_rhs",
        "solve_nm",
        "lstsq",
        "asnumpy_B",
        "asnumpy_m",
        "host_post_ellipse_reorder",
    ]
    print(f"\n=== Stage breakdown nt={nt_label} GPU path ===")
    print(f"{'stage':<28} {'ms':>10}")
    print("-" * 40)
    total = 0.0
    max_k, max_v = "", 0.0
    for k in keys:
        v = stages_gpu.get(k, 0.0)
        total += v
        if v > max_v:
            max_v, max_k = v, k
        print(f"{k:<28} {v:>10.2f}")
    print("-" * 40)
    print(f"{'sum(stages)':<28} {total:>10.2f}")
    print(f"largest stall: {max_k} ({max_v:.2f} ms)")
    if stages_gpu.get("B_bytes"):
        print(f"B_host size: {stages_gpu['B_bytes'] / 1e6:.1f} MB")


def main():
    import cupy as cp

    print("device:", cp.cuda.runtime.getDeviceCount())
    for nt in [87600]:
        try_nts = [87600, 24 * 365 * 50]
        for nt_try in try_nts:
            try:
                warmup_gpu(nt_try, gpu=True)
                stages_gpu = profile_stages(nt_try, gpu=True)
                stages_cpu = profile_stages(nt_try, gpu=False)
                print_table(nt_try, stages_gpu)
                print(f"\n=== Stage breakdown nt={nt_try} CPU path ===")
                keys = [
                    "host_init_norm_slvinit",
                    "cnstitsel_host",
                    "ut_E_xp_or_ut_E",
                    "basis_hstack",
                    "lstsq",
                    "host_post_ellipse_reorder",
                ]
                for k in keys:
                    print(f"{k:<28} {stages_cpu.get(k, 0.0):>10.2f}")
            except cp.cuda.memory.OutOfMemoryError:
                print(f"OOM at nt={nt_try}, skipping larger")
                if nt_try == 87600:
                    raise
                break

    print("\n=== ut_E CPU vs GPU (median of 3, nt=87600) ===")
    nt = 87600
    cpu_e = time_ut_E_only(nt, gpu=False)
    gpu_e = time_ut_E_only(nt, gpu=True)
    print(f"ut_E CPU:  {cpu_e:.2f} ms")
    print(f"ut_E_xp GPU: {gpu_e:.2f} ms")
    print(f"ratio CPU/GPU: {cpu_e / gpu_e:.2f}x")

    print("\n=== Full solve p50/p95 (1 warmup + 8 reps, nt=87600) ===")
    p50_cpu, p95_cpu = time_full_solve(87600, gpu=False)
    p50_gpu, p95_gpu = time_full_solve(87600, gpu=True)
    print(f"CPU p50={p50_cpu:.1f} ms p95={p95_cpu:.1f} ms")
    print(f"GPU p50={p50_gpu:.1f} ms p95={p95_gpu:.1f} ms")
    print(f"speedup p50 CPU/GPU: {p50_cpu / p50_gpu:.2f}x")


if __name__ == "__main__":
    main()
