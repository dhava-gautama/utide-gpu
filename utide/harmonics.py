"""
Function ut_E() returns complex exponential basis functions
for a given set of frequencies.
"""

import numpy as np

from ._harmonics_common import linearized_freqs  # noqa: F401 — public re-export

__all__ = ["linearized_freqs", "ut_E", "FUV"]


def ut_E(t, tref, frq, lind, lat, ngflgs, prefilt):
    """
    Compute complex exponential basis function.

    Parameters
    ----------
    t : array_like or float (nt,)
        time in days
    tref : float
        reference time in days
    frq : array_like or float (nc,)
        frequencies in cph
    lind : array_like or int (nc,)
        indices of constituents
    lat : float
        latitude, degrees N
    nflgs : array_like, bool
        [NodsatLint NodsatNone GwchLint GwchNone]
    prefilt : {None, mapping}
        MATLAB UTide ``PreFilt`` (``P``, ``frq``, ``rng``), or empty/None.

    Returns
    -------
    E : array (nt, nc)
        complex exponential basis function; always returned as 2-D array
    """
    from ._harmonics_xp import ut_E_xp

    return ut_E_xp(np, t, tref, frq, lind, lat, ngflgs, prefilt=prefilt)


def FUV(t, tref, lind, lat, ngflgs):
    """
    UT_FUV()
    compute nodal/satellite correction factors and astronomical argument
    inputs
      t = times [datenum UTC] (nt x 1)
      tref = reference time [datenum UTC] (1 x 1)
      lind = list indices of constituents in ut_constants.mat (nc x 1)
      lat = latitude [deg N] (1 x 1)
      ngflgs = [NodsatLint NodsatNone GwchLint GwchNone] each 0/1
    output
      F = real nodsat correction to amplitude [unitless] (nt x nc)
      U = nodsat correction to phase [cycles] (nt x nc)
      V = astronomical argument [cycles] (nt x nc)
    UTide v1p0 9/2011 d.codiga@gso.uri.edu
    (uses parts of t_vuf.m from t_tide, Pawlowicz et al 2002)
    """
    from ._harmonics_xp import _FUV, get_tables

    tab = get_tables(np)
    return _FUV(np, t, tref, lind, lat, tab, ngflgs)
