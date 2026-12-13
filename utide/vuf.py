"""
Nodal factors and astronomical arguments for named constituents (t_vuf spirit).
"""

import numpy as np

from ._ut_constants import constit_index_dict
from .astronomy import astron, ut_astron
from .harmonics import FUV
from .utilities import Bunch


def _ngflgs_from_nodal_phase(nodal=True, phase="Greenwich"):
    """Map public nodal/phase options to harmonics.FUV ngflgs."""
    nodsatlint = nodsatnone = gwchlint = gwchnone = False
    if nodal == "linear_time":
        nodsatlint = True
    elif nodal is False or nodal == "off":
        nodsatnone = True
    elif nodal is not True and nodal != "on":
        raise ValueError(
            "nodal must be True/'on', False/'off', or 'linear_time'",
        )

    if phase == "linear_time":
        gwchlint = True
    elif phase == "raw":
        gwchnone = True
    elif phase != "Greenwich":
        raise ValueError("phase must be 'Greenwich', 'raw', or 'linear_time'")

    return [nodsatlint, nodsatnone, gwchlint, gwchnone]


def vuf(t, names, lat=0.0, tref=None, nodal=True, phase="Greenwich"):
    """
    Nodal amplitude factor and phase corrections for constituents at *t*.

    Mirrors the role of MATLAB t_tide ``t_vuf``: returns ``u`` and ``v`` in
    cycles and dimensionless ``f``, using the same FUV machinery as harmonic
    analysis.

    Parameters
    ----------
    t : array_like
        Times in days (same convention as :func:`utide.solve`).
    names : sequence of str
        Standard constituent names (e.g. ``M2``, ``K1``).
    lat : float, optional
        Latitude in degrees north (default 0).
    tref : float, optional
        Reference time for linearized nodal/phase modes; default is mean *t*.
    nodal, phase : optional
        As in :func:`utide.solve` (default nodal on, Greenwich phase).

    Returns
    -------
    out : Bunch
        ``u``, ``v``, ``f`` arrays with shape ``(len(t), len(names))``, plus
        ``name`` (constituent list).
    """
    t = np.atleast_1d(np.asarray(t, dtype=float)).reshape(-1)
    if tref is None:
        tref = float(np.nanmean(t)) if len(t) else 0.0

    names = [str(n).strip() for n in names]
    lind = np.asarray([constit_index_dict[n] for n in names], dtype=int)
    ngflgs = _ngflgs_from_nodal_phase(nodal, phase)
    F, U, V = FUV(t, tref, lind, float(lat), ngflgs)
    return Bunch(name=names, u=U, v=V, f=F)


__all__ = ["astron", "vuf", "ut_astron"]
