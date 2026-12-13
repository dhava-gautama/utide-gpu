"""CPU harmonics vs numpy-backend ``ut_E_xp`` / ``_FUV`` agreement."""

import numpy as np
from numpy.testing import assert_allclose

import utide.harmonics as harm
from utide._harmonics_xp import (
    _FUV,
    get_tables,
    ut_E_xp,
    ut_ols_gram_rhs_xp,
    ut_ols_rhs_packed_xp,
)

_TAB = get_tables(np)


def _case():
    t = np.linspace(7.3e5, 7.3e5 + 10.0, 64)
    tref = t[len(t) // 2]
    lind = np.array([0, 5, 10, 50], dtype=int)
    frq = np.array([0.08, 0.12, 0.15, 0.2])
    return t, tref, lind, frq, 41.5


def test_ut_E_default_ngflgs():
    t, tref, lind, frq, lat = _case()
    ng = [0, 0, 0, 0]
    E_ref = harm.ut_E(t, tref, frq, lind, lat, ng, None)
    E_xp = ut_E_xp(np, t, tref, frq, lind, lat, ng, tab=_TAB)
    assert_allclose(E_ref, E_xp, rtol=1e-11, atol=0)


def test_ut_E_nodal_none_greenwich():
    """nodal=False, phase=Greenwich → ngflgs [0, 1, 0, 0]; not the raw-phase fast path."""
    t, tref, lind, frq, lat = _case()
    ng = [0, 1, 0, 0]
    E_ref = harm.ut_E(t, tref, frq, lind, lat, ng, None)
    E_xp = ut_E_xp(np, t, tref, frq, lind, lat, ng, tab=_TAB)
    assert_allclose(E_ref, E_xp, rtol=1e-11, atol=0)
    ng_raw = [0, 1, 0, 1]
    E_raw = ut_E_xp(np, t, tref, frq, lind, lat, ng_raw, tab=_TAB)
    assert np.max(np.abs(E_ref - E_raw)) > 1.0


def test_FUV_linearized_nodal_and_gwch():
    t, tref, lind, _, lat = _case()
    for ng in ([1, 0, 1, 0], [0, 0, 1, 1]):
        F, U, V = harm.FUV(t, tref, lind, lat, ng)
        Fx, Ux, Vx = _FUV(np, t, tref, lind, lat, _TAB, ng)
        assert_allclose(F, Fx, rtol=1e-11, atol=0)
        assert_allclose(U, Ux, rtol=1e-11, atol=0)
        assert_allclose(V, Vx, rtol=1e-11, atol=0)


def test_FUV_selected_matches_full_constit_set():
    """Packed FUV for a subset must match columns from all-constituent FUV."""
    t, tref, lind, _, lat = _case()
    ng = [0, 0, 0, 0]
    nfreq = _TAB.nfreq
    lind_all = np.arange(nfreq, dtype=int)
    F, U, V = _FUV(np, t, tref, lind_all, lat, _TAB, ng)
    Fx, Ux, Vx = _FUV(np, t, tref, lind, lat, _TAB, ng)
    assert_allclose(F[:, lind], Fx, rtol=1e-11, atol=0)
    assert_allclose(U[:, lind], Ux, rtol=1e-11, atol=0)
    assert_allclose(V[:, lind], Vx, rtol=1e-11, atol=0)


def test_scalar_lind_0d_array():
    """0-d constituent index (e.g. from infer tables) must not break _FUV / ut_E."""
    t, tref, _, frq, lat = _case()
    lind_scalar = np.array(47)
    ng = [0, 0, 0, 0]
    frq_one = np.array([frq[0]])
    F, U, V = harm.FUV(t, tref, lind_scalar, lat, ng)
    Fx, Ux, Vx = _FUV(np, t, tref, lind_scalar, lat, _TAB, ng)
    assert_allclose(F, Fx, rtol=1e-11, atol=0)
    assert_allclose(U, Ux, rtol=1e-11, atol=0)
    assert_allclose(V, Vx, rtol=1e-11, atol=0)
    E_ref = harm.ut_E(t, tref, frq_one, lind_scalar, lat, ng, None)
    E_xp = ut_E_xp(np, t, tref, frq_one, lind_scalar, lat, ng, tab=_TAB)
    assert_allclose(E_ref, E_xp, rtol=1e-11, atol=0)


def test_numpy_ols_gram_rhs_does_not_need_cuda():
    """CPU backend must not compile or launch the fused FUV Gram kernel."""
    t, tref, lind, frq, lat = _case()
    X = np.sin(t)
    tau = t - tref
    assert (
        ut_ols_gram_rhs_xp(np, t, tref, frq, lind, lat, [0, 0, 0, 0], X, trend_col=tau)
        is None
    )


def test_packed_rhs_matches_complex_E():
    """``(n, nt)`` real/imag GEMV must match ``E^H x`` / ``E^T x`` from interleaved E."""
    from utide._solve import _ols_rhs_from_E

    rng = np.random.default_rng(0)
    nt, n = 96, 5
    E = rng.normal(size=(nt, n)) + 1j * rng.normal(size=(nt, n))
    x = rng.normal(size=nt)
    tau = rng.normal(size=nt)
    r0 = _ols_rhs_from_E(np, E, x, tau, True)
    Er = np.ascontiguousarray(E.real.T)
    Ei = np.ascontiguousarray(E.imag.T)
    r1 = ut_ols_rhs_packed_xp(np, Er, Ei, x, tau, True)
    assert_allclose(r0, r1, rtol=1e-12, atol=1e-12)
    xc = x + 1j * rng.normal(size=nt)
    r2 = _ols_rhs_from_E(np, E, xc, tau, True)
    r3 = ut_ols_rhs_packed_xp(np, Er, Ei, xc, tau, True)
    assert_allclose(r2, r3, rtol=1e-12, atol=1e-12)
