"""Compact 10y GPU OLS NE vs CPU QR (WSL RTX)."""

import gc
import time

import numpy as np

CONSTIT = ["M2", "S2", "N2", "K2", "K1", "O1", "P1", "Q1"]
EPOCH = "2000-01-01"
LAT = 45.0
KW = {
    "constit": CONSTIT,
    "trend": True,
    "nodal": True,
    "epoch": EPOCH,
    "conf_int": "none",
    "verbose": False,
    "method": "ols",
}
NT = 87600


def synth():
    rng = np.random.default_rng(7)
    t = np.arange(NT, dtype=np.float64) / 24.0
    fr = [1 / 12.42, 1 / 12.0, 1 / 12.66, 1 / 12.37, 1 / 23.93, 1 / 25.82]
    y = sum(np.cos(2 * np.pi * f * 24 * t + i * 0.7) for i, f in enumerate(fr))
    y = y + 0.05 * rng.standard_normal(NT)
    return t, y


def pct(xs):
    a = np.asarray(xs, dtype=float)
    return float(np.percentile(a, 50)), float(np.percentile(a, 95))


def main():
    import cupy as cp

    import utide
    from utide._backend import get_xp
    from utide._harmonics_xp import ut_E_xp
    from utide._solve import (
        _complete_ols,
        _complete_ols_from_E,
        _ols_gram_rhs_from_E,
        _process_opts,
        _slvinit,
    )
    from utide.constituent_selection import ut_cnstitsel

    t, y = synth()

    def sync():
        cp.cuda.Device().synchronize()

    c0 = utide.solve(t, y, lat=LAT, gpu=False, **KW)
    c1 = utide.solve(t, y, lat=LAT, gpu=True, **KW)
    order = [list(c1["name"]).index(n) for n in c0["name"]]
    dA = float(np.max(np.abs(c0["A"] - c1["A"][order])))
    print(f"max|dA| GPU-NE vs CPU-QR: {dA:.3e}")
    print(f"n_constit={len(c0['name'])} A_M2ish={c0['A'][0]:.6f}")

    utide.solve(t, y, lat=LAT, gpu=True, **KW)
    sync()
    utide.solve(t, y, lat=LAT, gpu=False, **KW)

    def bench(gpu, n=5):
        times = []
        for _ in range(n):
            gc.collect()
            if gpu:
                cp.get_default_memory_pool().free_all_blocks()
            t0 = time.perf_counter()
            utide.solve(t, y, lat=LAT, gpu=gpu, **KW)
            if gpu:
                sync()
            times.append((time.perf_counter() - t0) * 1000)
        return times

    cpu = bench(False)
    gpu = bench(True)
    p50c, p95c = pct(cpu)
    p50g, p95g = pct(gpu)
    print(f"CPU p50={p50c:.2f} ms p95={p95c:.2f} ms")
    print(f"GPU p50={p50g:.2f} ms p95={p95g:.2f} ms  speedup={p50c / p50g:.2f}x")
    need = p50c / 500.0
    print(f"500x needs GPU <= {need:.3f} ms; still_blocked={p50g > need}")

    xp = get_xp(True)
    opt = _process_opts({**KW, "gpu": True}, is_2D=False)
    _tin, t_arr, u_arr, _v, tref, lor, _elor, optp = _slvinit(t, y, None, LAT, **opt)
    cnstit, _coef = ut_cnstitsel(
        tref,
        optp["rmin"] / (24 * lor),
        optp["cnstit"],
        optp["infer"],
        shallow=optp.newopts.shallow,
    )
    ngflgs = [
        optp["nodsatlint"],
        optp["nodsatnone"],
        optp["gwchlint"],
        optp["gwchnone"],
    ]
    t_dev = xp.asarray(t_arr)

    def ms_stage(fn, n=5):
        xs = []
        for _ in range(n):
            t0 = time.perf_counter()
            fn()
            sync()
            xs.append((time.perf_counter() - t0) * 1000)
        return pct(xs)

    def f_ute():
        return ut_E_xp(
            xp,
            t_dev,
            tref,
            cnstit.NR.frq,
            cnstit.NR.lind,
            LAT,
            ngflgs,
            precision="double",
        )

    E = f_ute()
    sync()
    B = xp.hstack(
        (
            E,
            E.conj(),
            xp.ones((NT, 1), dtype=E.real.dtype),
            xp.asarray((t_arr - tref) / lor)[:, None].astype(E.real.dtype),
        ),
    )
    xraw = xp.asarray(u_arr, dtype=B.dtype)
    print("B shape", tuple(int(x) for x in B.shape), B.dtype)

    p50, p95 = ms_stage(f_ute)
    print(f"ut_E_xp p50={p50:.2f} p95={p95:.2f} ms")

    def f_gram():
        G = B.conj().T @ B
        rhs = B.conj().T @ xraw
        return G, rhs

    G, rhs = f_gram()
    sync()
    p50, p95 = ms_stage(f_gram)
    print(f"gram/rhs B p50={p50:.2f} p95={p95:.2f} ms")

    tau = xp.asarray((t_arr - tref) / lor, dtype=E.real.dtype)

    def f_gram_E():
        return _ols_gram_rhs_from_E(xp, E, xraw, trend_col=tau, include_mean=True)

    f_gram_E()
    sync()
    p50, p95 = ms_stage(f_gram_E)
    print(f"gram/rhs from_E p50={p50:.2f} p95={p95:.2f} ms")

    def f_from_E():
        return _complete_ols_from_E(
            xp,
            E,
            xraw,
            trend_col=tau,
            include_mean=True,
            use_ne=True,
        )

    f_from_E()
    sync()
    p50, p95 = ms_stage(f_from_E)
    print(f"from_E NE p50={p50:.2f} p95={p95:.2f} ms")

    def f_solve():
        return xp.linalg.solve(G, rhs)

    _complete_ols(xp, B, xraw, use_ne=True)
    sync()
    p50, p95 = ms_stage(f_solve)
    print(f"solve nm p50={p50:.2f} p95={p95:.2f} ms")

    def f_lstsq():
        return xp.linalg.lstsq(B, xraw, rcond=None)[0]

    f_lstsq()
    sync()
    p50, p95 = ms_stage(f_lstsq)
    print(f"QR lstsq p50={p50:.2f} p95={p95:.2f} ms")
    print("cond(G)", float(xp.linalg.cond(G)))


if __name__ == "__main__":
    main()
