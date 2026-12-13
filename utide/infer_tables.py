"""Build ``infer=`` option dicts in a t_tide-style tabular form.

Optional stock presets mirror well-known t_tide demo / equilibrium ratios.
They are approximate coastal defaults for short records, not site-specific
calibration. Prefer nearby long-record ratios when available.

Sources
-------
- ``ttide_demo`` / ``P1_from_K1`` / ``K2_from_S2``: exact values from
  Pawlowicz et al. (2002) t_tide ``t_demo`` (``infername`` / ``infamp`` /
  ``infphase`` for P1←K1 and K2←S2).
- ``N2_from_M2`` / ``Q1_from_O1``: equilibrium amplitude ratios with zero
  phase offset (common short-record defaults; see e.g. Pugh & Woodworth
  and coastal practice notes). Local ratios can differ substantially.
"""

from .utilities import Bunch

# Row format: (inferred, reference, amp_ratio, phase_lag_deg)
_ROW_P1_K1 = ("P1", "K1", 0.33093, -7.07)
_ROW_K2_S2 = ("K2", "S2", 0.27215, -22.40)
_ROW_N2_M2 = ("N2", "M2", 0.1915, 0.0)
_ROW_Q1_O1 = ("Q1", "O1", 0.1946, 0.0)

#: Named inference tables. Values are sequences of
#: ``(inferred, reference, amp_ratio, phase_lag_deg)`` rows.
PRESETS = {
    "P1_from_K1": (_ROW_P1_K1,),
    "K2_from_S2": (_ROW_K2_S2,),
    "N2_from_M2": (_ROW_N2_M2,),
    "Q1_from_O1": (_ROW_Q1_O1,),
    "ttide_demo": (_ROW_P1_K1, _ROW_K2_S2),
    "coastal_major": (_ROW_P1_K1, _ROW_K2_S2, _ROW_N2_M2, _ROW_Q1_O1),
}


def list_infer_presets():
    """
    Return sorted names of stock ``infer`` presets.

    Use with :func:`make_infer_config`::

        make_infer_config(preset="ttide_demo")
        make_infer_config(preset=["P1_from_K1", "N2_from_M2"])
    """
    return tuple(sorted(PRESETS))


def _table_from_preset(preset):
    if isinstance(preset, str):
        names = (preset,)
    else:
        try:
            names = tuple(preset)
        except TypeError as err:
            raise ValueError(
                "preset must be a preset name (str) or a sequence of names",
            ) from err
        if not names or any(not isinstance(n, str) for n in names):
            raise ValueError(
                "preset must be a preset name (str) or a sequence of names",
            )
    rows = []
    for name in names:
        key = name.strip()
        if key not in PRESETS:
            known = ", ".join(list_infer_presets())
            raise ValueError(f"unknown infer preset {name!r}; known: {known}")
        rows.extend(PRESETS[key])
    return rows


def make_infer_config(
    inferred_names=None,
    reference_names=None,
    amp_ratios=None,
    phase_offsets=None,
    *,
    table=None,
    preset=None,
    approximate=False,
):
    """
    Build an ``infer`` option dict accepted by :func:`utide.solve`.

    Pass one of:

    - parallel sequences (**inferred_names**, **reference_names**,
      **amp_ratios**, **phase_offsets**);
    - a compact **table** of rows; or
    - a stock **preset** name (or sequence of names) from
      :func:`list_infer_presets`.

    **table** format (t_tide-style inference list), one inferred constituent
    per row::

        (inferred_name, reference_name, amp_ratio, phase_lag_deg)

    *amp_ratio* is the inferred-to-reference amplitude ratio (unitless).
    *phase_lag_deg* is the Greenwich phase lag of the inferred constituent
    minus that of the reference (degrees), matching UTide's ``phase_offsets``
    convention used in :func:`utide.solve` (see also ``tests/test_HNL.py``).

    Stock presets are approximate coastal defaults (see module docstring),
    not site-specific calibration.

    Parameters
    ----------
    inferred_names, reference_names : sequence of str, optional
        Names of inferred and reference constituents (same length).
    amp_ratios, phase_offsets : sequence of float, optional
        Amplitude ratios and phase offsets in degrees. Length N (scalar
        series) or 2N (2-D / complex, matching :func:`utide.solve`).
    table : sequence of 4-tuples, optional
        ``(inferred, reference, amp_ratio, phase_lag_deg)`` rows.
    preset : str or sequence of str, optional
        Name(s) from :func:`list_infer_presets`. Multiple names concatenate
        their rows (order preserved).
    approximate : bool, optional
        If True, use UTide's approximate inference path (``infer.approximate``).

    Returns
    -------
    Bunch
        Mapping with keys ``inferred_names``, ``reference_names``,
        ``amp_ratios``, ``phase_offsets``, and ``approximate``.
    """
    sequence_args = (inferred_names, reference_names, amp_ratios, phase_offsets)
    n_sources = sum(x is not None for x in (table, preset))
    if n_sources > 1:
        raise ValueError("pass only one of preset= or table=, not both")
    if preset is not None:
        if any(x is not None for x in sequence_args):
            raise ValueError(
                "pass either preset= or the name/ratio sequences, not both",
            )
        table = _table_from_preset(preset)

    if table is not None:
        if any(x is not None for x in sequence_args):
            raise ValueError("pass either table= or the name/ratio sequences, not both")
        try:
            rows = [tuple(row) for row in table]
        except TypeError as err:
            raise ValueError("table must be a sequence of 4-element rows") from err
        if not rows:
            raise ValueError("table must be non-empty")
        inferred_names, reference_names, amp_ratios, phase_offsets = [], [], [], []
        for i, row in enumerate(rows):
            if len(row) != 4:
                raise ValueError(
                    f"table row {i} must be (inferred, reference, amp_ratio, phase_lag_deg)",
                )
            inf, ref, ar, ph = row
            inferred_names.append(str(inf).strip())
            reference_names.append(str(ref).strip())
            amp_ratios.append(float(ar))
            phase_offsets.append(float(ph))
    elif inferred_names is None or reference_names is None:
        raise ValueError(
            "inferred_names and reference_names are required when table/preset are omitted",
        )
    else:
        inferred_names = [str(n).strip() for n in inferred_names]
        reference_names = [str(n).strip() for n in reference_names]

    nI = len(inferred_names)
    if len(reference_names) != nI:
        raise ValueError("inferred_names and reference_names must have the same length")
    if amp_ratios is None or phase_offsets is None:
        raise ValueError(
            "amp_ratios and phase_offsets are required when table is omitted",
        )
    n_ar = len(amp_ratios)
    n_ph = len(phase_offsets)
    if n_ar != n_ph or n_ar not in (nI, 2 * nI):
        raise ValueError(
            f"amp_ratios and phase_offsets must have length {nI} (scalar) or {2 * nI} (2-D / complex)",
        )

    return Bunch(
        inferred_names=tuple(inferred_names),
        reference_names=tuple(reference_names),
        amp_ratios=list(map(float, amp_ratios)),
        phase_offsets=list(map(float, phase_offsets)),
        approximate=bool(approximate),
    )
