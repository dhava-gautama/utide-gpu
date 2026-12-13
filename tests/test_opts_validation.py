"""Invalid public solve/solve_many kwargs raise ValueError."""

import datetime

import numpy as np
import pytest

from utide import reconstruct, reconstruct_many, solve, solve_many
from utide._opts import (
    validate_chunk_size,
    validate_conf_int,
    validate_constit,
    validate_epoch,
    validate_gappy,
    validate_gpu,
    validate_gpu_precision,
    validate_lat_bin,
    validate_method,
    validate_min_pe,
    validate_min_snr,
    validate_nodal,
    validate_phase,
    validate_rayleigh_min,
    validate_reconstruct_constit,
    validate_robust_kw,
    validate_solver,
    validate_trend,
    validate_verbose,
    validate_white,
)

t = np.arange(48) / 24.0
u = np.cos(2 * np.pi * t / 0.5175)
_SOLVE_OK = {
    "lat": 45,
    "constit": ["M2"],
    "conf_int": "none",
    "epoch": "python",
    "verbose": False,
}
_MANY_OK = {
    "lat": 45,
    "constit": ["M2"],
    "conf_int": "none",
    "epoch": "python",
    "verbose": False,
    "gpu": False,
}


def test_validate_method():
    assert validate_method("ols") == "ols"
    assert validate_method("robust") == "robust"
    with pytest.raises(ValueError, match="method must be"):
        validate_method("lstsq")
    with pytest.raises(ValueError, match="method must be"):
        validate_method(True)


def test_validate_conf_int():
    assert validate_conf_int("none") == "none"
    with pytest.raises(ValueError, match="conf_int"):
        validate_conf_int("boot")
    with pytest.raises(ValueError, match="conf_int"):
        validate_conf_int(True)


def test_validate_gappy():
    assert validate_gappy("ne") == "ne"
    with pytest.raises(ValueError, match="gappy must be"):
        validate_gappy("drop")


def test_validate_nodal_phase():
    assert validate_nodal(True) is True
    assert validate_nodal(False) is False
    assert validate_nodal("linear_time") == "linear_time"
    with pytest.raises(ValueError, match="nodal must be"):
        validate_nodal("yes")
    with pytest.raises(ValueError, match="nodal must be"):
        validate_nodal(1)
    assert validate_phase("Greenwich") == "Greenwich"
    with pytest.raises(ValueError, match="phase must be"):
        validate_phase("utc")


def test_validate_bool_opts():
    assert validate_white(False) is False
    assert validate_trend(True) is True
    assert validate_gpu(np.True_) is True
    with pytest.raises(ValueError, match="white must be a bool"):
        validate_white(0)
    with pytest.raises(ValueError, match="trend must be a bool"):
        validate_trend("yes")
    with pytest.raises(ValueError, match="gpu must be a bool"):
        validate_gpu("True")


def test_validate_constit():
    assert validate_constit("auto") == "auto"
    assert validate_constit(["M2", "S2"]) == ["M2", "S2"]
    with pytest.raises(ValueError, match="not a string"):
        validate_constit("M2")
    with pytest.raises(ValueError, match="unknown constituent name in constit"):
        validate_constit(["M2", "NOT_A_TIDE"])
    with pytest.raises(ValueError, match="non-empty"):
        validate_constit([])
    with pytest.raises(ValueError, match="sequence of constituent names"):
        validate_constit(None)


def test_validate_rayleigh_min():
    assert validate_rayleigh_min(1) == 1.0
    assert validate_rayleigh_min(0.95) == 0.95
    with pytest.raises(ValueError, match="Rayleigh_min"):
        validate_rayleigh_min(-0.1)
    with pytest.raises(ValueError, match="Rayleigh_min"):
        validate_rayleigh_min(True)
    with pytest.raises(ValueError, match="Rayleigh_min"):
        validate_rayleigh_min("1")
    with pytest.raises(ValueError, match="Rayleigh_min"):
        validate_rayleigh_min(np.inf)


def test_validate_epoch():
    assert validate_epoch(None) is None
    assert validate_epoch("python") == "python"
    assert validate_epoch("matlab") == "matlab"
    assert validate_epoch("2000-01-01") == "2000-01-01"
    assert validate_epoch(datetime.date(2000, 1, 1)) == datetime.date(2000, 1, 1)
    with pytest.raises(ValueError, match="epoch must be"):
        validate_epoch(True)
    with pytest.raises(ValueError, match="epoch must be"):
        validate_epoch(123)
    with pytest.raises(ValueError, match="epoch must be"):
        validate_epoch("not-a-date")


def test_validate_gpu_precision():
    assert validate_gpu_precision("double") == "double"
    assert validate_gpu_precision("single") == "single"
    with pytest.raises(ValueError, match="gpu_precision must be"):
        validate_gpu_precision("float32")
    with pytest.raises(ValueError, match="gpu_precision must be"):
        validate_gpu_precision(True)


def test_validate_solver():
    assert validate_solver("lstsq") == "lstsq"
    assert validate_solver("normal") == "normal"
    with pytest.raises(ValueError, match="solver must be"):
        validate_solver("auto")
    with pytest.raises(ValueError, match="solver must be"):
        validate_solver(None)


def test_validate_verbose():
    assert validate_verbose(False) is False
    assert validate_verbose(np.True_) is True
    with pytest.raises(ValueError, match="verbose must be a bool"):
        validate_verbose(0)
    with pytest.raises(ValueError, match="verbose must be a bool"):
        validate_verbose("False")


def test_validate_lat_bin():
    assert validate_lat_bin(2) == 2.0
    assert validate_lat_bin(0.5) == 0.5
    with pytest.raises(ValueError, match="lat_bin"):
        validate_lat_bin(0)
    with pytest.raises(ValueError, match="lat_bin"):
        validate_lat_bin(-1)
    with pytest.raises(ValueError, match="lat_bin"):
        validate_lat_bin(True)
    with pytest.raises(ValueError, match="lat_bin"):
        validate_lat_bin("2")
    with pytest.raises(ValueError, match="lat_bin"):
        validate_lat_bin(np.inf)


def test_validate_chunk_size():
    assert validate_chunk_size(None) is None
    assert validate_chunk_size(8) == 8
    with pytest.raises(ValueError, match="chunk_size"):
        validate_chunk_size(0)
    with pytest.raises(ValueError, match="chunk_size"):
        validate_chunk_size(-1)
    with pytest.raises(ValueError, match="chunk_size"):
        validate_chunk_size(True)
    with pytest.raises(ValueError, match="chunk_size"):
        validate_chunk_size(1.5)


def test_validate_robust_kw():
    assert validate_robust_kw(None) == {"weight_function": "cauchy"}
    kw = {"weight_function": "huber", "maxit": 10}
    assert validate_robust_kw(kw) is kw
    with pytest.raises(ValueError, match="robust_kw must be a dict"):
        validate_robust_kw("cauchy")
    with pytest.raises(ValueError, match="robust_kw must be a dict"):
        validate_robust_kw(["cauchy"])


@pytest.mark.parametrize(
    "kw",
    [
        {"method": "qr"},
        {"conf_int": "bootstrap"},
        {"nodal": "on"},
        {"phase": "utc"},
        {"white": 1},
        {"trend": 0},
        {"gpu": "yes"},
        {"constit": "M2"},
        {"Rayleigh_min": -1},
        {"epoch": 0},
        {"gpu_precision": "float32"},
        {"verbose": 1},
        {"robust_kw": "cauchy"},
    ],
)
def test_solve_rejects_bad_kwargs(kw):
    with pytest.raises(ValueError):
        solve(t, u, **{**_SOLVE_OK, **kw})


@pytest.mark.parametrize(
    "kw",
    [
        {"method": "qr"},
        {"conf_int": "bootstrap"},
        {"gappy": "drop"},
        {"nodal": "on"},
        {"phase": "utc"},
        {"white": 1},
        {"trend": 0},
        {"gpu": "yes"},
        {"constit": "M2"},
        {"Rayleigh_min": -1},
        {"epoch": True},
        {"gpu_precision": "fp32"},
        {"verbose": 0},
        {"solver": "auto"},
        {"lat_bin": 0},
        {"chunk_size": -3},
        {"robust_kw": ["cauchy"]},
    ],
)
def test_solve_many_rejects_bad_kwargs(kw):
    with pytest.raises(ValueError):
        solve_many(t, u, **{**_MANY_OK, **kw})


def test_validate_min_snr_pe():
    assert validate_min_snr(0) == 0.0
    assert validate_min_snr(2) == 2.0
    assert validate_min_pe(5.0) == 5.0
    with pytest.raises(ValueError, match="min_SNR"):
        validate_min_snr(-1)
    with pytest.raises(ValueError, match="min_SNR"):
        validate_min_snr(True)
    with pytest.raises(ValueError, match="min_SNR"):
        validate_min_snr("2")
    with pytest.raises(ValueError, match="min_SNR"):
        validate_min_snr(np.inf)
    with pytest.raises(ValueError, match="min_PE"):
        validate_min_pe(-0.1)
    with pytest.raises(ValueError, match="min_PE"):
        validate_min_pe(False)


def test_validate_reconstruct_constit():
    assert validate_reconstruct_constit(None) is None
    assert validate_reconstruct_constit(["M2", "S2"]) == ["M2", "S2"]
    with pytest.raises(ValueError, match="not a string"):
        validate_reconstruct_constit("M2")
    with pytest.raises(ValueError, match="not a string"):
        validate_reconstruct_constit("auto")
    with pytest.raises(ValueError, match="unknown constituent name in constit"):
        validate_reconstruct_constit(["M2", "NOT_A_TIDE"])
    with pytest.raises(ValueError, match="non-empty"):
        validate_reconstruct_constit([])


def _tiny_coef():
    return solve(t, u, **_SOLVE_OK)


def _tiny_many():
    return solve_many(t, np.column_stack([u, 0.9 * u]), **_MANY_OK)


@pytest.mark.parametrize(
    "kw",
    [
        {"min_SNR": -1},
        {"min_SNR": True},
        {"min_SNR": "2"},
        {"min_PE": -0.1},
        {"min_PE": False},
        {"constit": "M2"},
        {"constit": ["NOT_A_TIDE"]},
        {"constit": []},
        {"gpu": "yes"},
        {"epoch": 0},
        {"verbose": 1},
    ],
)
def test_reconstruct_rejects_bad_kwargs(kw):
    coef = _tiny_coef()
    with pytest.raises(ValueError):
        reconstruct(t, coef, **{"epoch": "python", "verbose": False, **kw})


@pytest.mark.parametrize(
    "kw",
    [
        {"min_SNR": -1},
        {"min_SNR": True},
        {"min_PE": np.inf},
        {"constit": "M2"},
        {"constit": ["NOT_A_TIDE"]},
        {"gpu": "yes"},
        {"epoch": True},
    ],
)
def test_reconstruct_many_rejects_bad_kwargs(kw):
    om = _tiny_many()
    with pytest.raises(ValueError):
        reconstruct_many(t, om, **{"epoch": "python", "gpu": False, **kw})


def test_reconstruct_rejects_constit_not_in_coef():
    coef = _tiny_coef()
    with pytest.raises(ValueError, match="not present in coef"):
        reconstruct(t, coef, epoch="python", constit=["S2"], verbose=False)


def test_reconstruct_rejects_2d_t():
    coef = _tiny_coef()
    t2 = np.column_stack([t, t])
    with pytest.raises(ValueError, match="t must be a 1-D array"):
        reconstruct(t2, coef, epoch="python", verbose=False)
    om = _tiny_many()
    with pytest.raises(ValueError, match="t must be a 1-D array"):
        reconstruct_many(t2, om, epoch="python", gpu=False)
