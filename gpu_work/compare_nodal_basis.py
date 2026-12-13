#!/usr/bin/env python3
"""NumPy vs CuPy ut_E_xp parity for nodal=False (ngflgs [0,1,0,0]).

Run on a CUDA host:
  PYTHONPATH=. python gpu_work/compare_nodal_basis.py
"""

from __future__ import annotations

import numpy as np

from utide._harmonics_xp import get_tables, ut_E_xp
from utide.constituent_selection import ut_cnstitsel


def main() -> None:
    try:
        import cupy as cp
    except ImportError:
        print("cupy not installed; only checking NumPy self-consistency")
        cp = None

    t = np.linspace(7.3e5, 7.3e5 + 365.0, 500)
    tref = float(0.5 * (t[0] + t[-1]))
    constit = ["M2", "S2", "K1", "O1"]
    cnstit, _ = ut_cnstitsel(tref, 1e-4, constit, None)
    lat = 45.0
    ng = [0, 1, 0, 0]

    E_np = ut_E_xp(
        np,
        t,
        tref,
        cnstit.NR.frq,
        cnstit.NR.lind,
        lat,
        ng,
        tab=get_tables(np),
    )
    print(f"numpy self: max|E|= {np.max(np.abs(E_np)):.6g}")

    if cp is None:
        return

    E_cp = ut_E_xp(cp, cp.asarray(t), tref, cnstit.NR.frq, cnstit.NR.lind, lat, ng)
    diff = np.max(np.abs(E_np - cp.asnumpy(E_cp)))
    rel = diff / np.max(np.abs(E_np))
    print(f"numpy vs cupy basis: max abs diff {diff:.3e}, rel {rel:.3e}")


if __name__ == "__main__":
    main()
