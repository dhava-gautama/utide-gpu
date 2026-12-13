"""
Host-side harmonic bookkeeping shared by ``harmonics`` and ``_harmonics_xp``.

NumPy tables and shallow/satellite index prep live here once; backends only
transfer arrays to the device.
"""

import numpy as np

from ._ut_constants import ut_constants
from .astronomy import ut_astron

const = ut_constants.const
sat = ut_constants.sat
shallow = ut_constants.shallow

_nshallow = np.ma.masked_invalid(const.nshallow)
_ishallow = np.ma.masked_invalid(const.ishallow)
not_shallow = _ishallow.mask
nshallow = _nshallow.compressed().astype(int)
ishallow = _ishallow.compressed().astype(int) - 1
kshallow = np.nonzero(~not_shallow)[0]


def linearized_freqs(tref, copy=True):
    """Linearize constituent frequencies at ``tref`` (cycles per hour).

    Rayleigh selection in ``ut_cnstitsel`` still uses ``const.df``; this array
    only fills ``coef.aux.frq`` / NR frequencies. One-slot cache: ``_FUV`` may
    call this more than once with the same ``tref``.

    ``copy=False`` returns the cached array; callers must not mutate it.
    """
    global _linfreq_tref, _linfreq_val
    tref_f = float(np.asarray(tref, dtype=np.float64).reshape(-1)[0])
    if _linfreq_val is None or tref_f != _linfreq_tref:
        astro, ader = ut_astron(tref_f)
        freq = np.array(const.freq, dtype=np.float64, copy=True)
        freq[not_shallow] = (_doodson_ns @ ader).reshape(-1) / 24.0
        freq[_sh_k] = (freq[_sh_j] * _sh_coef).sum(axis=1)
        _linfreq_tref = tref_f
        _linfreq_val = freq
    if copy:
        return _linfreq_val.copy()
    return _linfreq_val


def shallow_host_entries():
    """Per-shallow constituent gather data on the host (for ``_Tables``)."""
    entries = []
    for i0, nshal, k in zip(ishallow, nshallow, kshallow, strict=False):
        ik = slice(i0, i0 + nshal)
        j = shallow.iname[ik] - 1
        coef = shallow.coef[ik][:, None]
        entries.append((int(k), j, coef, np.abs(coef)))
    return entries


def shallow_gather_pack():
    """Padded (nshallow x 4) gather tables for one-shot shallow F/U/V updates."""
    entries = shallow_host_entries()
    nsh = len(entries)
    width = 4
    sh_k = np.empty(nsh, dtype=np.int32)
    sh_j = np.zeros((nsh, width), dtype=np.int32)
    sh_coef = np.zeros((nsh, width), dtype=np.float64)
    sh_acoef = np.zeros((nsh, width), dtype=np.float64)
    for i, (k, j, coef, acoef) in enumerate(entries):
        sh_k[i] = k
        n = len(j)
        sh_j[i, :n] = j
        sh_coef[i, :n] = coef.ravel()
        sh_acoef[i, :n] = acoef.ravel()
    return sh_k, sh_j, sh_coef, sh_acoef


# Shallow parents are never themselves shallow (checked vs ut_constants), so
# one gather/sum matches the historical sequential loop.
_sh_k, _sh_j, _sh_coef, _sh_acoef = shallow_gather_pack()
_doodson_ns = np.ascontiguousarray(const.doodson[not_shallow, :], dtype=np.float64)
_linfreq_tref = None
_linfreq_val = None


def satellite_selection_matrix():
    """(nfreq x nsat) matrix: one matmul replaces the iconst grouping loop."""
    nfreq = const.isat.shape[0]
    nsat = sat.iconst.shape[0]
    satsel = np.zeros((nfreq, nsat))
    satsel[sat.iconst - 1, np.arange(nsat)] = 1.0
    return satsel, nfreq
