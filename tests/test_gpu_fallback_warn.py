"""GPU fallback warnings when CuPy is unavailable or options are unsupported."""

import warnings

import numpy as np
import pytest

from utide import make_infer_config, reconstruct, reconstruct_many, solve, solve_many
from utide._backend import gpu_available

EPOCH = "2000-01-01"


def test_solve_gpu_infer_on_device_or_skip():
    t = np.arange(24 * 14) / 24.0
    u = np.cos(2 * np.pi * t / 12.42) + 0.1 * np.random.default_rng(0).standard_normal(
        len(t),
    )
    infer = make_infer_config(table=[("S2", "M2", 0.4, 10.0)])
    kw = {
        "lat": 45,
        "constit": ["M2", "K1", "O1"],
        "conf_int": "none",
        "infer": infer,
        "epoch": EPOCH,
        "verbose": False,
    }
    c_cpu = solve(t, u, gpu=False, **kw)
    if not gpu_available():
        with pytest.raises(RuntimeError, match="CuPy"):
            solve(t, u, gpu=True, **kw)
        return
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        c_gpu = solve(t, u, gpu=True, **kw)
    fallback = [
        w
        for w in record
        if issubclass(w.category, UserWarning) and "CPU fallback" in str(w.message)
    ]
    assert not fallback
    idx_cpu = {n: i for i, n in enumerate(c_cpu.name)}
    idx_gpu = {n: i for i, n in enumerate(c_gpu.name)}
    for n in c_cpu.name:
        assert np.allclose(
            c_cpu.A[idx_cpu[n]],
            c_gpu.A[idx_gpu[n]],
            rtol=1e-9,
            atol=1e-11,
        )


def test_reconstruct_gpu_on_device_or_raises():
    t = np.arange(24 * 14) / 24.0
    u = np.cos(2 * np.pi * t / 12.42)
    coef = solve(
        t,
        u,
        lat=45,
        constit=["M2", "K1"],
        conf_int="none",
        epoch=EPOCH,
        verbose=False,
        gpu=False,
    )
    om = solve_many(
        t,
        np.column_stack([u, 0.8 * u]),
        lat=45,
        constit=["M2", "K1"],
        conf_int="none",
        epoch=EPOCH,
        verbose=False,
        gpu=False,
    )
    rkw = {"epoch": EPOCH, "min_SNR": 0, "min_PE": 0}
    if not gpu_available():
        with pytest.raises(RuntimeError, match="CuPy"):
            reconstruct(t, coef, gpu=True, verbose=False, **rkw)
        with pytest.raises(RuntimeError, match="CuPy"):
            reconstruct_many(t, om, gpu=True, **rkw)
        return
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        reconstruct(t, coef, gpu=True, verbose=False, **rkw)
        reconstruct_many(t, om, gpu=True, **rkw)
    fallback = [
        w
        for w in record
        if issubclass(w.category, UserWarning) and "CPU fallback" in str(w.message)
    ]
    assert not fallback
