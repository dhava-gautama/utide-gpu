"""10y hourly solve(gpu=True, conf_int=none) p50/p95 + host vs device stages."""

import gc
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore")

CONSTIT = ["M2", "S2", "N2", "K2", "K1", "O1", "P1", "Q1"]
EPOCH = "2000-01-01"
LAT = 45.0
NT = 87600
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
    u = sum(np.cos(2 * np.pi * f * 24 * t + i * 0.7) for i, f in enumerate(fr))
    u = u + 0.05 * rng.standard_normal(nt)
    return t, u


def sync():
    import cupy as cp

    cp.cuda.Device().synchronize()


def pct(xs, p):
    return float(np.percentile(np.asarray(xs, dtype=float), p))


def byname(c):
    return {str(n).strip(): a for n, a in zip(c.name, c.A, strict=False)}


def bench(t, u, gpu, reps=5):
    import cupy as cp

    import utide

    xs = []
    last = None
    for _ in range(reps):
        gc.collect()
        if gpu:
            cp.get_default_memory_pool().free_all_blocks()
        t0 = time.perf_counter()
        last = utide.solve(t, u, lat=LAT, gpu=gpu, **KW)
        if gpu:
            sync()
        xs.append((time.perf_counter() - t0) * 1e3)
    return xs, last


def stages(t, u, gpu=True):
    from utide._backend import asnumpy, get_xp
    from utide._harmonics_xp import ut_E_xp
    from utide._solve import (
        _complete_ols_from_E,
        _complete_ols_gpu_from_fuv,
        _process_opts,
        _reorder,
        _slvinit,
    )
    from utide.constituent_selection import ut_cnstitsel
    from utide.ellipse_params import ut_cs2cep

    xp = get_xp(gpu)
    out = {}
    t0 = time.perf_counter()
    opts = _process_opts({**KW, "gpu": gpu}, False)
    out["host_process_opts"] = (time.perf_counter() - t0) * 1e3
    t0 = time.perf_counter()
    packed = _slvinit(t, u, None, LAT, **opts)
    out["host_slvinit"] = (time.perf_counter() - t0) * 1e3
    _tin, t_arr, u_arr, _v, tref, lor, _elor, opt = packed
    t0 = time.perf_counter()
    cnstit, coef = ut_cnstitsel(
        tref,
        opt["rmin"] / (24 * lor),
        opt["cnstit"],
        opt["infer"],
        shallow=opt.newopts.shallow,
    )
    out["host_cnstitsel"] = (time.perf_counter() - t0) * 1e3
    ngflgs = [opt["nodsatlint"], opt["nodsatnone"], opt["gwchlint"], opt["gwchnone"]]
    t0 = time.perf_counter()
    E = ut_E_xp(
        xp,
        xp.asarray(t_arr),
        tref,
        cnstit.NR.frq,
        cnstit.NR.lind,
        LAT,
        ngflgs,
        precision="double",
    )
    if gpu:
        sync()
    out["ut_E"] = (time.perf_counter() - t0) * 1e3
    trend = xp.asarray((t_arr - tref) / lor, dtype=E.real.dtype)
    xraw = xp.asarray(u_arr) if gpu else u_arr
    xraw_c = xp.asarray(u_arr, dtype=E.dtype) if gpu else u_arr
    t0 = time.perf_counter()
    m = _complete_ols_from_E(
        xp,
        E,
        xraw_c,
        trend_col=trend,
        include_mean=True,
        use_ne=True,
    )
    if gpu:
        sync()
    out["from_E_NE"] = (time.perf_counter() - t0) * 1e3
    t0 = time.perf_counter()
    m_f = None
    if gpu:
        m_f = _complete_ols_gpu_from_fuv(
            xp,
            xp.asarray(t_arr),
            tref,
            cnstit.NR.frq,
            cnstit.NR.lind,
            LAT,
            ngflgs,
            xraw,
            trend_col=trend,
            include_mean=True,
        )
        sync()
    out["fused_fuv_gram"] = (time.perf_counter() - t0) * 1e3
    out["fused_used"] = float(m_f is not None)
    t0 = time.perf_counter()
    m = asnumpy(m)
    if gpu:
        sync()
    out["asnumpy_m"] = (time.perf_counter() - t0) * 1e3
    t0 = time.perf_counter()
    nNR, nR = coef.nNR, coef.nR
    ap = np.hstack((m[:nNR], m[2 * nNR : 2 * nNR + nR]))
    am = np.hstack((m[nNR : 2 * nNR], m[2 * nNR + nR : 2 * nNR + 2 * nR]))
    Xu = np.real(ap + am)
    Yu = -np.imag(ap - am)
    coef["A"], _, _, coef["g"] = ut_cs2cep(Xu, Yu)
    coef["mean"] = np.real(m[-2])
    coef["slope"] = np.real(m[-1]) / lor
    coef = _reorder(coef, opt)
    out["host_ellipse_reorder"] = (time.perf_counter() - t0) * 1e3
    return out


def main():
    import cupy as cp

    import utide

    print("devices", cp.cuda.runtime.getDeviceCount())
    t, u = synth(NT)
    t0 = time.perf_counter()
    utide.solve(t, u, lat=LAT, gpu=True, **KW)
    sync()
    print("GPU cold warmup ms", (time.perf_counter() - t0) * 1e3)
    utide.solve(t, u, lat=LAT, gpu=False, **KW)

    cpu_ms, cpu_c = bench(t, u, False)
    gpu_ms, gpu_c = bench(t, u, True)
    dc, dg = byname(cpu_c), byname(gpu_c)
    dA = max(abs(dc[k] - dg[k]) for k in dc)
    print("CPU p50/p95", pct(cpu_ms, 50), pct(cpu_ms, 95), "ms", cpu_ms)
    print(
        "GPU p50/p95 (live GPU solve)",
        pct(gpu_ms, 50),
        pct(gpu_ms, 95),
        "ms",
        gpu_ms,
    )
    print("speedup p50", pct(cpu_ms, 50) / pct(gpu_ms, 50))
    print("max|dA|", dA)

    stages(t, u, True)
    xs = [stages(t, u, True) for _ in range(3)]
    keys = list(xs[0])
    print("STAGE GPU median ms")
    for k in keys:
        med = float(np.median([d[k] for d in xs]))
        print(f"  {k:24s} {med:8.3f}")
    host_keys = (
        "host_process_opts",
        "host_slvinit",
        "host_cnstitsel",
        "asnumpy_m",
        "host_ellipse_reorder",
    )
    print("fused_used", bool(xs[0].get("fused_used")))
    host = sum(float(np.median([d[k] for d in xs])) for k in host_keys)
    fused = float(np.median([d["fused_fuv_gram"] for d in xs]))
    old_dev = float(np.median([d["ut_E"] for d in xs])) + float(
        np.median([d["from_E_NE"] for d in xs]),
    )
    print("host leftover", host)
    print("device fused FUV+Gram", fused)
    print("device ut_E+from_E (legacy split)", old_dev)
    print("stage sum (host+fused)", host + fused)
    print("500x budget ms", pct(cpu_ms, 50) / 500.0)
    print("full GPU minus stage sum (python glue)", pct(gpu_ms, 50) - (host + fused))


if __name__ == "__main__":
    main()
