"""
Predict tides from harmonic constants without an observational solve (t_xtide spirit).
"""

import numpy as np

from ._reconstruct import reconstruct
from ._ut_constants import constit_index_dict, ut_constants
from .utilities import Bunch
from .vuf import _ngflgs_from_nodal_phase


def _coef_like(const):
    if isinstance(const, dict) and not isinstance(const, Bunch):
        return Bunch(const)
    return const


def _has_reconstruct_aux(coef):
    try:
        aux = coef["aux"]
    except (KeyError, TypeError):
        return False
    return (
        aux is not None
        and aux.get("reftime") is not None
        and aux.get("lind") is not None
        and aux.get("opt") is not None
    )


def _minimal_coef_to_bunch(const, lat, tref, nodal, phase, trend=False):
    const = _coef_like(const)
    if "name" not in const:
        raise ValueError("const must include constituent names (key 'name')")

    names = [str(n).strip() for n in np.asarray(const["name"], dtype=object).tolist()]
    lind = np.asarray([constit_index_dict[n] for n in names], dtype=int)
    frq = ut_constants.const.freq[lind]

    twodim = "Lsmaj" in const
    if twodim:
        required = ("Lsmaj", "Lsmin", "theta", "g")
    else:
        required = ("A", "g")
    missing = [k for k in required if k not in const]
    if missing:
        raise ValueError(f"const missing required fields: {missing}")

    ngflgs = _ngflgs_from_nodal_phase(nodal, phase)
    ng = {
        k: bool(v)
        for k, v in zip(
            ("nodsatlint", "nodsatnone", "gwchlint", "gwchnone"),
            ngflgs,
            strict=False,
        )
    }
    opt = Bunch(
        twodim=twodim,
        notrend=not trend,
        nodiagn=1,
        prefilt=[],
        **ng,
    )

    out = Bunch(name=np.asarray(names, dtype=object))
    out["frq"] = frq
    if twodim:
        for key in ("Lsmaj", "Lsmin", "theta", "g"):
            out[key] = np.asarray(const[key], dtype=float)
        out["umean"] = float(const.get("umean", 0.0))
        out["vmean"] = float(const.get("vmean", 0.0))
        if trend:
            out["uslope"] = float(const.get("uslope", 0.0))
            out["vslope"] = float(const.get("vslope", 0.0))
    else:
        out["A"] = np.asarray(const["A"], dtype=float)
        out["g"] = np.asarray(const["g"], dtype=float)
        out["mean"] = float(const.get("mean", 0.0))
        if trend:
            out["slope"] = float(const.get("slope", 0.0))

    out["aux"] = Bunch(
        reftime=float(tref),
        lat=float(lat),
        frq=frq,
        lind=lind,
        opt=opt,
    )
    return out


def predict_constants(
    t,
    const,
    lat=None,
    epoch=None,
    nodal=True,
    phase="Greenwich",
    tref=None,
    trend=None,
    verbose=False,
    gpu=False,
):
    """
    Predict a tidal time series from harmonic constants (no solve step).

    *const* may be a full :func:`utide.solve` result or a minimal mapping with
    ``name`` and amplitude / phase fields (``A``/``g``, or 2-D ellipse fields).
    Uses :func:`utide.reconstruct` internally.
    """
    const = _coef_like(const)
    if _has_reconstruct_aux(const):
        coef = const
    else:
        if lat is None:
            raise ValueError("lat is required when const is not a full solve result")
        t_arr = np.atleast_1d(np.asarray(t, dtype=float))
        if tref is None:
            good = np.isfinite(t_arr)
            tref = float(np.mean(t_arr[good])) if np.any(good) else 0.0
        if trend is None:
            trend = "slope" in const or "uslope" in const
        coef = _minimal_coef_to_bunch(const, lat, tref, nodal, phase, trend=trend)

    return reconstruct(
        t,
        coef,
        epoch=epoch,
        verbose=verbose,
        min_SNR=0,
        min_PE=0,
        gpu=gpu,
    )
