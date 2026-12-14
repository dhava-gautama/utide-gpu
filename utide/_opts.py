"""Option validators for solve / reconstruct (public kwargs)."""

import numpy as np

from ._time_conversion import _epoch_offset
from ._ut_constants import constit_index_dict


def validate_shallow(shallow):
    if shallow is None or shallow == () or shallow == []:
        return None
    if isinstance(shallow, str):
        raise ValueError(
            "shallow must be a sequence of constituent names, not a string",
        )
    try:
        names = list(shallow)
    except TypeError as err:
        raise ValueError("shallow must be a sequence of constituent names") from err
    for name in names:
        key = str(name).strip()
        if key not in constit_index_dict:
            raise ValueError(f"unknown constituent name in shallow: {key!r}")
    return tuple(str(n).strip() for n in names)


def validate_infer(infer, is_2D):
    if infer is None or infer == "none":
        return None
    # Docstring / public API accept a plain dict or Bunch; normalize to Bunch
    # so attribute access (infer.inferred_names) works everywhere downstream.
    from .utilities import Bunch

    if isinstance(infer, dict) and not isinstance(infer, Bunch):
        infer = Bunch(infer)
    required_keys = {"inferred_names", "reference_names", "amp_ratios", "phase_offsets"}
    keys = set(infer.keys())
    if keys < required_keys:
        raise ValueError(f"infer option must include {required_keys}")
    nI = len(infer.inferred_names)
    if len(infer.reference_names) != nI:
        raise ValueError("inferred_names must be same  length as reference_names")
    nratios = 2 * nI if is_2D else nI
    if len(infer.amp_ratios) != nratios or len(infer.phase_offsets) != nratios:
        raise ValueError(f"ratios and offsets need to have length {nratios:d}")
    if "approximate" not in infer:
        infer.approximate = False
    return infer


def validate_mc_n(n):
    if isinstance(n, bool) or not isinstance(n, int):
        raise ValueError("MC_n must be a positive integer")
    if n < 1:
        raise ValueError("MC_n must be a positive integer")
    return n


def _require_bool(name, value):
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    raise ValueError(f"{name} must be a bool")


def validate_white(white):
    return _require_bool("white", white)


def validate_trend(trend):
    return _require_bool("trend", trend)


def validate_gpu(gpu):
    return _require_bool("gpu", gpu)


def validate_method(method):
    if method not in ("ols", "robust"):
        raise ValueError("method must be 'ols' or 'robust'")
    return method


def validate_conf_int(conf_int):
    if conf_int not in ("linear", "MC", "none"):
        raise ValueError("'conf_int' must be 'linear', 'MC', or 'none'")
    return conf_int


def validate_gappy(gappy):
    if gappy not in ("auto", "group", "ne"):
        raise ValueError("gappy must be 'auto', 'group', or 'ne'")
    return gappy


def validate_nodal(nodal):
    if nodal == "linear_time":
        return nodal
    if isinstance(nodal, (bool, np.bool_)):
        return bool(nodal)
    raise ValueError("nodal must be True, False, or 'linear_time'")


def validate_phase(phase):
    if phase not in ("Greenwich", "linear_time", "raw"):
        raise ValueError("phase must be 'Greenwich', 'linear_time', or 'raw'")
    return phase


def validate_constit(constit):
    if constit == "auto":
        return "auto"
    if isinstance(constit, str):
        raise ValueError(
            "constit must be 'auto' or a sequence of constituent names, not a string",
        )
    try:
        names = list(constit)
    except TypeError as err:
        raise ValueError(
            "constit must be 'auto' or a sequence of constituent names",
        ) from err
    if not names:
        raise ValueError("constit sequence must be non-empty")
    out = []
    for name in names:
        key = str(name).strip()
        if key not in constit_index_dict:
            raise ValueError(f"unknown constituent name in constit: {key!r}")
        out.append(key)
    return out


def _validate_finite_nonneg(name, value):
    if isinstance(value, bool) or not isinstance(
        value,
        (int, float, np.integer, np.floating),
    ):
        raise ValueError(f"{name} must be a finite non-negative number")
    value = float(value)
    if not np.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite non-negative number")
    return value


def validate_rayleigh_min(rmin):
    return _validate_finite_nonneg("Rayleigh_min", rmin)


def validate_min_snr(min_SNR):
    return _validate_finite_nonneg("min_SNR", min_SNR)


def validate_min_pe(min_PE):
    return _validate_finite_nonneg("min_PE", min_PE)


def validate_reconstruct_constit(constit):
    """``None`` or a non-empty sequence of catalog names (not ``'auto'``)."""
    if constit is None:
        return None
    if isinstance(constit, str):
        raise ValueError(
            "constit must be a sequence of constituent names, not a string",
        )
    return validate_constit(constit)


def validate_epoch(epoch):
    if epoch is None:
        return None
    if isinstance(epoch, (bool, int, float, np.bool_, np.integer, np.floating)):
        raise ValueError("epoch must be None, 'python', 'matlab', or a date/datetime")
    try:
        _epoch_offset(epoch)
    except (TypeError, ValueError) as err:
        raise ValueError(
            "epoch must be None, 'python', 'matlab', or a date/datetime",
        ) from err
    return epoch


def validate_gpu_precision(gpu_precision):
    if gpu_precision not in ("double", "single"):
        raise ValueError("gpu_precision must be 'double' or 'single'")
    return gpu_precision


def validate_solver(solver):
    if solver not in ("lstsq", "normal"):
        raise ValueError("solver must be 'lstsq' or 'normal'")
    return solver


def validate_verbose(verbose):
    return _require_bool("verbose", verbose)


def validate_lat_bin(lat_bin):
    if isinstance(lat_bin, bool) or not isinstance(
        lat_bin,
        (int, float, np.integer, np.floating),
    ):
        raise ValueError("lat_bin must be a finite positive number")
    lat_bin = float(lat_bin)
    if not np.isfinite(lat_bin) or lat_bin <= 0:
        raise ValueError("lat_bin must be a finite positive number")
    return lat_bin


def validate_chunk_size(chunk_size):
    if chunk_size is None:
        return None
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int):
        raise ValueError("chunk_size must be None or a positive integer")
    if chunk_size < 1:
        raise ValueError("chunk_size must be None or a positive integer")
    return chunk_size


def validate_robust_kw(robust_kw):
    if robust_kw is None:
        return {"weight_function": "cauchy"}
    if not isinstance(robust_kw, dict):
        raise ValueError("robust_kw must be a dict")
    return robust_kw


def validate_prefilt(prefilt):
    """MATLAB UTide ``PreFilt``: mapping with ``P``, ``frq``, ``rng``, or None.

    ``P`` / ``frq`` are equal-length 1-D arrays (``frq`` in cph). ``rng`` is a
    length-2 min/max of acceptable ``|P|``; out-of-range or non-finite samples
    become 1 when applied in ``ut_E``. Empty / None means no correction.
    """
    if prefilt is None or prefilt == [] or prefilt == () or prefilt == {}:
        return None
    if not hasattr(prefilt, "keys"):
        raise ValueError(
            "prefilt must be None or a mapping with keys P, frq, rng (MATLAB UTide PreFilt)",
        )
    keys = set(prefilt.keys())
    required = {"P", "frq", "rng"}
    if not required <= keys:
        raise ValueError(f"prefilt must include keys {sorted(required)}")
    frq = np.asarray(prefilt["frq"], dtype=float).ravel()
    P = np.asarray(prefilt["P"]).ravel()
    rng = np.asarray(prefilt["rng"], dtype=float).ravel()
    if frq.size < 2 or P.size != frq.size:
        raise ValueError("prefilt.frq and prefilt.P must be 1-D of equal length >= 2")
    if rng.size != 2 or not np.all(np.isfinite(rng)):
        raise ValueError("prefilt.rng must be a finite length-2 [min, max] of |P|")
    if float(rng[0]) > float(rng[1]):
        raise ValueError("prefilt.rng min must be <= max")
    # Stable order for interp1-style lookup.
    order = np.argsort(frq)
    frq = frq[order]
    P = P[order]
    if np.any(np.diff(frq) <= 0):
        raise ValueError("prefilt.frq must be strictly increasing after sort")
    return {"P": P, "frq": frq, "rng": rng.astype(float)}


def validate_order_constit(arg, have_snr):
    available = ["PE", "frequency"]
    if have_snr:
        available.append("SNR")
    if arg is None:
        return "PE"
    if isinstance(arg, str) and arg in available:
        return arg
    if not isinstance(arg, str) and np.iterable(arg):
        names = []
        for name in arg:
            key = str(name).strip()
            if key not in constit_index_dict:
                raise ValueError(f"unknown constituent name in order_constit: {key!r}")
            names.append(key)
        if not names:
            raise ValueError("order_constit sequence must be non-empty")
        return names
    raise ValueError(
        f"order_constit must be one of {available} or a sequence of constituents, not '{arg}'",
    )
