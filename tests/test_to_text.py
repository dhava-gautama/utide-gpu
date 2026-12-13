"""to_text report helper."""

import tempfile

from utide import solve, to_text

EPOCH = "2000-01-01"
CONSTIT = ["M2", "S2"]


def test_to_text_contains_names_and_writes_file():
    import numpy as np

    t = np.arange(24 * 10) / 24.0
    u = np.cos(2 * np.pi * t / (12.42 / 24))
    coef = solve(
        t,
        u,
        lat=25.0,
        constit=CONSTIT,
        epoch=EPOCH,
        conf_int="none",
        verbose=False,
    )
    text = to_text(coef)
    assert isinstance(text, str)
    for name in CONSTIT:
        assert name in text
    assert "method=" in text  # from aux.rundescr

    with tempfile.NamedTemporaryFile(mode="w+", suffix=".txt", delete=False) as tmp:
        path = tmp.name
    try:
        to_text(coef, path=path)
        with open(path, encoding="utf-8") as fh:
            saved = fh.read()
        assert saved == text
    finally:
        import os

        os.unlink(path)
