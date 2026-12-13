"""Lightweight property-based smoke tests (Hypothesis)."""

import numpy as np
import pytest

pytest.importorskip("hypothesis")
from hypothesis import given, settings
from hypothesis import strategies as st

from utide import solve
from utide._ut_constants import ut_constants

_ts = 735604.0
_duration = 12.0
_t = np.linspace(_ts, _ts + _duration, 200)
_tref = 0.5 * (_t[0] + _t[-1])
_lat = 45.5
_freq_cpd = 24 * ut_constants.const.freq
_m2 = 48 - 1

_SOLVE_KW = {
    "constit": ["M2"],
    "phase": "raw",
    "nodal": False,
    "trend": False,
    "method": "ols",
    "conf_int": "none",
    "verbose": False,
    "epoch": "python",
}


@given(
    amp=st.floats(min_value=0.05, max_value=3.0),
    phase_deg=st.floats(min_value=0.0, max_value=360.0, exclude_max=True),
)
@settings(max_examples=25, deadline=None)
def test_ols_amp_nonneg_phase_in_range(amp, phase_deg):
    arg = 2 * np.pi * (_t - _tref) * _freq_cpd[_m2] - np.deg2rad(phase_deg)
    u = amp * np.cos(arg) + 1e-6 * np.random.randn(len(_t))
    coef = solve(_t, u, lat=_lat, **_SOLVE_KW)
    assert np.all(coef.A >= 0)
    assert np.all(coef.g >= 0)
    assert np.all(coef.g < 360)
