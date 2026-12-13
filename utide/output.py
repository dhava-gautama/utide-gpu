"""
ASCII output helpers (t_tide ``output`` spirit).
"""

from .diagnostics import summary


def to_text(coef, path=None):
    """
    Build an ASCII report: optional run description plus constituent table.

    Parameters
    ----------
    coef : Bunch
        Result of :func:`utide.solve` or compatible structure.
    path : str or path-like, optional
        If given, write the report to this file.

    Returns
    -------
    str
        Full report text.
    """
    parts = []
    aux = coef.get("aux") if hasattr(coef, "get") else getattr(coef, "aux", None)
    if aux is not None:
        rd = (
            aux.get("rundescr")
            if hasattr(aux, "get")
            else getattr(aux, "rundescr", None)
        )
        if rd:
            parts.append(str(rd).strip())
            parts.append("")

    parts.append(summary(coef, print=False).rstrip())
    text = "\n".join(parts) + "\n"

    if path is not None:
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text)
    return text
