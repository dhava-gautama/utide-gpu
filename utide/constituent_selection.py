from collections import OrderedDict

import numpy as np

from ._ut_constants import constit_index_dict, ut_constants
from .harmonics import linearized_freqs
from .utilities import Bunch

_CNSTITSEL_CACHE = OrderedDict()
_CNSTITSEL_CACHE_MAX = 64


def _cnstitsel_cache_key(tref, minres, incnstit, infer, shallow):
    tref_f = float(tref)
    if incnstit == "auto":
        constit_k = ("auto", float(minres))
    else:
        constit_k = ("list", tuple(str(n) for n in incnstit))
    if infer is None:
        infer_k = None
    else:
        infer_k = (
            tuple(infer.inferred_names),
            tuple(infer.reference_names),
            tuple(np.asarray(infer.amp_ratios, dtype=float).ravel()),
            tuple(np.asarray(infer.phase_offsets, dtype=float).ravel()),
            bool(getattr(infer, "approximate", False)),
        )
    return (tref_f, constit_k, infer_k, shallow)


def _clone_coef(coef):
    """Shallow-safe coef for solve (reorder mutates name/frq/lind)."""
    out = Bunch()
    out.name = np.array(coef.name, copy=True)
    out.nR = coef.nR
    out.nNR = coef.nNR
    out.nI = coef.nI
    out.aux = Bunch(
        frq=np.array(coef.aux.frq, copy=True),
        lind=np.array(coef.aux.lind, copy=True),
        reftime=coef.aux.reftime,
    )
    return out


def _append_shallow_constituents(lind, shallow):
    """Append shallow/overtide indices not already in *lind* (dedupe, preserve order)."""
    if not shallow:
        return lind
    out = list(lind)
    seen = set(out)
    for name in shallow:
        idx = constit_index_dict[name]
        if idx not in seen:
            out.append(idx)
            seen.add(idx)
    return out


def ut_cnstitsel(tref, minres, incnstit, infer, shallow=None):
    """
    Select constituents and organize constituent data.

    inputs
      tref = reference time (UTC, days relative to Python datetime epoch)
      minres = freq separation (cph) used in decision tree
      incnstit = 'cnstit' input to ut_solv
      infer = 'opt.infer' input to ut_solv
      shallow = optional sequence of constituent names appended after NR selection
    outputs
      cnstit.NR.name = list of 4-char names of NR constits
      cnstit.NR.frq = frequencies (cph) of NR constits
      cnstit.NR.lind = list indices (in ut_constants.mat) of NR constits
      cnstit.R = empty if no inference; otherwise, for each (i'th) R constit:
          cnstit.R[i].name, .frq, .lind = as above, but for R constits
          cnstit.R[i].I[j].name, .frq, .lind = as above for j'th I constit
      coef.nNR, coef.nR, coef.nI = number non-reference, reference,
          inferred constituents
      coef.name = list of names of all constituents (NR, R, and I)
      coef.aux.frq = frequencies (cph) of all constituents
      coef.aux.lind = list indices of all constituents
      coef.aux.reftime = tref
    """

    const = ut_constants.const

    key = _cnstitsel_cache_key(tref, minres, incnstit, infer, shallow)
    hit = _CNSTITSEL_CACHE.get(key)
    if hit is not None:
        _CNSTITSEL_CACHE.move_to_end(key)
        cnstit, coef = hit
        return cnstit, _clone_coef(coef)

    cnstit = Bunch()
    coef = Bunch()

    freqs = linearized_freqs(tref, copy=False)

    # cnstit.NR
    cnstit["NR"] = Bunch()

    # if incnstit.lower() == 'auto':
    if incnstit == "auto":
        cnstit.NR.lind = list(np.where(const.df >= minres)[0])
    else:
        cnstit.NR.lind = [constit_index_dict[n] for n in incnstit]

    cnstit.NR.lind = _append_shallow_constituents(cnstit.NR.lind, shallow)

    # Remove from NR any R and I constituents.
    if infer is not None:
        RIset = set(infer.inferred_names) | set(infer.reference_names)
        RI_index_set = {constit_index_dict[n] for n in RIset}
        cnstit.NR.lind = [ind for ind in cnstit.NR.lind if ind not in RI_index_set]

    cnstit.NR.frq = freqs[cnstit.NR.lind]
    cnstit.NR.name = const.name[cnstit.NR.lind]
    nNR = len(cnstit.NR.frq)

    # cnstit.R
    nR = 0
    nI = 0
    cnstit.R = []

    if infer is not None:
        nI = len(infer.inferred_names)
        # Find unique reference names
        _r = infer.reference_names
        allrefs = list(OrderedDict(zip(_r, [1] * len(_r), strict=False)).keys())
        nR = len(allrefs)
        for _k, name in enumerate(allrefs):
            refstruct = Bunch(name=name)
            refstruct.lind = constit_index_dict[name]
            refstruct.frq = freqs[refstruct.lind]
            ind = [i for i, rname in enumerate(infer.reference_names) if name == rname]
            refstruct.nI = len(ind)
            refstruct.I = Bunch(Rp=[], Rm=[], name=[], lind=[], frq=[])  # noqa
            for lk, ilk in enumerate(ind):
                refstruct.I.Rp.append(
                    infer.amp_ratios[ilk]
                    * np.exp(1j * infer.phase_offsets[ilk] * np.pi / 180),
                )
                if len(infer.amp_ratios) > nI:
                    refstruct.I.Rm.append(
                        infer.amp_ratios[ilk + nI]
                        * np.exp(-1j * infer.phase_offsets[ilk + nI] * np.pi / 180),
                    )
                else:
                    refstruct.I.Rm.append(np.conj(refstruct.I.Rp[lk]))

                iname = infer.inferred_names[ilk]
                refstruct.I.name.append(iname)
                lind = constit_index_dict[iname]
                refstruct.I.lind.append(lind)
                refstruct.I.frq.append(freqs[lind])

            refstruct.I.Rp = np.array(refstruct.I.Rp)
            refstruct.I.Rm = np.array(refstruct.I.Rm)
            cnstit.R.append(refstruct)

    coef.name = list(cnstit.NR.name[:])
    coef.aux = Bunch(
        frq=list(cnstit.NR.frq[:]),
        lind=list(cnstit.NR.lind[:]),
        reftime=tref,
    )

    if infer is not None:
        # Append reference values, and then inferred values, to the lists.
        coef.name.extend(allrefs)
        coef.aux.frq.extend([_ref.frq for _ref in cnstit.R])
        coef.aux.lind.extend([_ref.lind for _ref in cnstit.R])
        for ref in cnstit.R:
            coef.name.extend(ref.I.name)
            coef.aux.frq.extend(ref.I.frq)
            coef.aux.lind.extend(ref.I.lind)

    coef.name = np.array(coef.name, dtype=object)
    coef.aux.frq = np.array(coef.aux.frq, dtype=float)
    coef.aux.lind = np.array(coef.aux.lind, dtype=int)

    coef.nR = nR
    coef.nNR = nNR
    coef.nI = nI

    _CNSTITSEL_CACHE[key] = (cnstit, coef)
    _CNSTITSEL_CACHE.move_to_end(key)
    while len(_CNSTITSEL_CACHE) > _CNSTITSEL_CACHE_MAX:
        _CNSTITSEL_CACHE.popitem(last=False)

    return cnstit, _clone_coef(coef)
