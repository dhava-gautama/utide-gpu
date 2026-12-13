"""CPU tests for MC_n wiring with Monte Carlo confidence intervals."""

import numpy as np
import pytest

from utide import solve
from utide._opts import validate_mc_n
from utide._ut_constants import constit_index_dict, ut_constants

ts = 735604
duration = 35
time = np.linspace(ts, ts + duration, 842)
tref = (time[-1] + time[0]) / 2
const = ut_constants.const
amps = [1.0, 0.5, 0.6, 0.1]
names = ["M2", "S2", "K1", "O1"]
cpds = [24 * const.freq[constit_index_dict[name]] for name in names]
tide = sum(
    amp * np.cos(2 * np.pi * (time - tref) * cpd)
    for amp, cpd in zip(amps, cpds, strict=False)
)
np.random.seed(1234)
time_series = tide + 1e-3 * np.random.randn(len(time))

_MC_KW = {
    "constit": names,
    "order_constit": "frequency",
    "phase": "raw",
    "nodal": False,
    "trend": False,
    "method": "ols",
    "conf_int": "MC",
    "Rayleigh_min": 0.95,
    "epoch": "python",
    "verbose": False,
}


def _assert_finite_mc_cis(coef):
    assert hasattr(coef, "A_ci") and hasattr(coef, "g_ci")
    assert np.all(np.isfinite(coef.A_ci))
    assert np.all(np.isfinite(coef.g_ci))
    assert np.all(coef.A_ci >= 0)
    assert np.all(coef.g_ci >= 0)


@pytest.mark.parametrize("mc_n", [20, 50])
def test_mc_n_produces_finite_confidence_intervals(mc_n):
    np.random.seed(42)
    coef = solve(time, time_series, lat=45, MC_n=mc_n, **_MC_KW)
    assert coef.aux.opt.nrlzn == mc_n
    _assert_finite_mc_cis(coef)


def test_mc_n_default_200():
    np.random.seed(7)
    coef = solve(time, time_series, lat=45, **_MC_KW)
    assert coef.aux.opt.nrlzn == 200
    _assert_finite_mc_cis(coef)


def test_validate_mc_n_rejects_invalid():
    with pytest.raises(ValueError, match="positive integer"):
        validate_mc_n(0)
    with pytest.raises(ValueError, match="positive integer"):
        validate_mc_n(1.5)
    with pytest.raises(ValueError, match="positive integer"):
        validate_mc_n(True)
