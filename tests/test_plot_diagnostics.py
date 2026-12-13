"""Optional plot_diagnostics (matplotlib)."""

import numpy as np
import pytest

from utide.plot_diagnostics import plot_diagnostics


def test_plot_diagnostics_import_error_without_matplotlib(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name == "matplotlib" or name.startswith("matplotlib."):
            raise ImportError("no matplotlib for test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    t = np.arange(10.0)
    obs = np.arange(10.0)
    with pytest.raises(ImportError, match="matplotlib"):
        plot_diagnostics(t, obs, fit=obs)


def test_plot_diagnostics_smoke():
    pytest.importorskip("matplotlib.pyplot")
    t = np.linspace(0, 5, 50)
    obs = np.sin(t)
    fit = np.sin(t) * 0.95
    fig = plot_diagnostics(t, obs, fit=fit)
    assert fig is not None
    import matplotlib.pyplot as plt

    plt.close(fig)
