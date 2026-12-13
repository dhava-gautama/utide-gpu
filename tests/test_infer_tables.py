"""Tests for t_tide-style infer table builder."""

import numpy as np
import pytest

from utide import list_infer_presets, make_infer_config, solve, solve_many
from utide.infer_tables import PRESETS


def test_make_infer_config_table_accepted_by_solve():
    nt = 24 * 31
    t = np.arange(nt) / 24.0
    u = (
        np.cos(2 * np.pi * t / 12.42)
        + 0.35 * np.cos(2 * np.pi * t / 12.0)
        + 0.1 * np.random.default_rng(0).standard_normal(nt)
    )
    ref = solve(
        t,
        u,
        lat=21,
        constit=["M2", "S2", "K1", "O1"],
        conf_int="none",
        epoch="1700-01-01",
        verbose=False,
    )
    idx = {n: i for i, n in enumerate(ref.name)}
    infer = make_infer_config(
        table=[
            (
                "S2",
                "M2",
                float(ref.A[idx["S2"]] / ref.A[idx["M2"]]),
                float(ref.g[idx["M2"]] - ref.g[idx["S2"]]),
            ),
        ],
    )
    coef = solve(
        t[: 24 * 7],
        u[: 24 * 7],
        lat=21,
        constit="auto",
        infer=infer,
        conf_int="none",
        epoch="1700-01-01",
        verbose=False,
    )
    assert "S2" in list(coef.name)
    assert "M2" in list(coef.name)


def test_make_infer_config_named_sequences():
    infer = make_infer_config(
        inferred_names=("N2",),
        reference_names=("M2",),
        amp_ratios=(0.2,),
        phase_offsets=(10.0,),
        approximate=True,
    )
    assert infer.inferred_names == ("N2",)
    assert infer.reference_names == ("M2",)
    assert infer.approximate is True


def test_make_infer_config_2d_ratios():
    infer = make_infer_config(
        inferred_names=("S2",),
        reference_names=("M2",),
        amp_ratios=(0.3, 0.31),
        phase_offsets=(5.0, 6.0),
    )
    assert len(infer.amp_ratios) == 2
    assert len(infer.phase_offsets) == 2


def test_make_infer_config_invalid_table_row():
    with pytest.raises(ValueError, match="table row"):
        make_infer_config(table=[("S2", "M2", 0.5)])


def test_make_infer_config_conflicting_args():
    with pytest.raises(ValueError, match="not both"):
        make_infer_config(
            inferred_names=("S2",),
            reference_names=("M2",),
            amp_ratios=(0.5,),
            phase_offsets=(1.0,),
            table=[("S2", "M2", 0.5, 1.0)],
        )


def test_list_infer_presets_and_preset_builds_valid_dict():
    names = list_infer_presets()
    assert "ttide_demo" in names
    assert names == tuple(sorted(PRESETS))
    infer = make_infer_config(preset="ttide_demo")
    assert infer.inferred_names == ("P1", "K2")
    assert infer.reference_names == ("K1", "S2")
    assert infer.amp_ratios == pytest.approx([0.33093, 0.27215])
    assert infer.phase_offsets == pytest.approx([-7.07, -22.40])
    assert infer.approximate is False


def test_make_infer_config_preset_named_rows():
    infer = make_infer_config(preset=["P1_from_K1", "N2_from_M2"])
    assert infer.inferred_names == ("P1", "N2")
    assert infer.reference_names == ("K1", "M2")
    assert infer.amp_ratios == pytest.approx([0.33093, 0.1915])


def test_make_infer_config_unknown_preset():
    with pytest.raises(ValueError, match="unknown infer preset"):
        make_infer_config(preset="not_a_real_preset")


def test_make_infer_config_preset_conflicts_with_table():
    with pytest.raises(ValueError, match="only one of preset"):
        make_infer_config(preset="ttide_demo", table=[("S2", "M2", 0.5, 0.0)])


def _short_signal(nt=24 * 40, seed=1):
    t = np.arange(nt, dtype=float) / 24.0
    rng = np.random.default_rng(seed)
    # Include energy near K1/S2 so inferred P1/K2 stay well-conditioned.
    u = (
        1.0 * np.cos(2 * np.pi * t / 12.42)
        + 0.4 * np.cos(2 * np.pi * t / 12.0)
        + 0.3 * np.cos(2 * np.pi * t / 23.93)
        + 0.05 * rng.standard_normal(nt)
    )
    return t, u


def test_solve_and_solve_many_with_ttide_demo_preset():
    t, u = _short_signal()
    infer = make_infer_config(preset="ttide_demo")
    kw = {
        "lat": 45.0,
        "constit": ["M2", "S2", "K1", "O1"],
        "infer": infer,
        "conf_int": "none",
        "epoch": "2000-01-01",
        "verbose": False,
    }
    coef = solve(t, u, **kw)
    assert "P1" in list(coef.name)
    assert "K2" in list(coef.name)
    assert np.all(np.isfinite(coef.A))
    assert np.all(coef.A >= 0)

    X = np.column_stack([u, 0.9 * u])
    out = solve_many(t, X, gpu=False, **kw)
    assert "P1" in list(out.name)
    assert "K2" in list(out.name)
    assert np.all(np.isfinite(out.A))


def test_gpu_solve_preset_lockstep_if_available():
    cupy = pytest.importorskip("cupy")
    try:
        if cupy.cuda.runtime.getDeviceCount() < 1:
            pytest.skip("no CUDA device")
    except Exception:
        pytest.skip("CUDA runtime unavailable")

    import warnings

    t, u = _short_signal(nt=24 * 20)
    infer = make_infer_config(preset="ttide_demo")
    kw = {
        "lat": 45.0,
        "constit": ["M2", "S2", "K1", "O1"],
        "infer": infer,
        "conf_int": "none",
        "epoch": "2000-01-01",
        "verbose": False,
    }
    cpu = solve(t, u, gpu=False, **kw)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        gpu = solve(t, u, gpu=True, **kw)
    assert not any("falling back to CPU" in str(w.message) for w in record)
    order = [list(gpu.name).index(n) for n in cpu.name]
    assert np.allclose(cpu.A, gpu.A[order], rtol=1e-8, atol=1e-10)
