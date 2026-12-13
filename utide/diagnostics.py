import numpy as np

from ._backend import energy_noise


def _nodal_phase_labels(opt):
    """Short nodal / phase mode strings from legacy opt flags."""
    if opt.get("nodsatnone"):
        nodal = "off"
    elif opt.get("nodsatlint"):
        nodal = "linear_time"
    else:
        nodal = "on"
    if opt.get("gwchnone"):
        phase = "raw"
    elif opt.get("gwchlint"):
        phase = "linear_time"
    else:
        phase = "Greenwich"
    return nodal, phase


def _conf_int_label(opt):
    new = opt.get("newopts")
    if new is not None:
        ci = new.conf_int
        if ci == "linear":
            return "linear"
        if ci == "MC":
            mc = getattr(new, "MC_n", opt.get("nrlzn", 200))
            return f"MC (n={mc})"
        return "none"
    if not opt.get("conf_int", True):
        return "none"
    if opt.get("linci"):
        return "linear"
    mc = opt.get("nrlzn", 200)
    return f"MC (n={mc})"


def ut_rundescr(opt, nNR, nR, nI, t, lat, lor=None, nobs=None):
    """
    Multi-line run summary (MATLAB UTide ``coef.aux.rundescr`` parity).
    """
    if nobs is None or lor is None:
        t = np.asarray(t, dtype=float)
        if nobs is None:
            nobs = len(t)
        if lor is None and nobs:
            lor = float(np.ptp(t)) if nobs > 1 else 0.0

    nodal, phase = _nodal_phase_labels(opt)
    new = opt.get("newopts")
    method = opt.get("method", "ols")
    trend = not opt.get("notrend", False)
    white = bool(opt.get("white", False))
    twodim = bool(opt.get("twodim", False))
    constit = opt.get("cnstit", "auto")
    if new is not None:
        method = new.method
        trend = new.trend
        white = new.white
        constit = new.constit

    lines = [
        f"method={method}, conf_int={_conf_int_label(opt)}, white={white}",
        f"nodal={nodal}, phase={phase}, trend={trend}, twodim={twodim}",
        f"constituents: nNR={nNR}, nR={nR}, nI={nI} (total={nNR + nR + nI})",
        f"constit selection: {constit!s}",
        f"record: nobs={nobs}, length={lor:.6g} days",
        f"latitude={lat}",
    ]
    return "\n".join(lines)


def ut_rundescr_many(
    *,
    nseries,
    nNR,
    nt,
    lor,
    lat,
    constit="auto",
    trend=True,
    nodal=True,
    phase="Greenwich",
    gpu=False,
    nR=0,
    nI=0,
    method="ols",
    conf_int="none",
    white=False,
):
    """Batch ``solve_many`` run summary (shared time base)."""
    lines = [
        "solve_many batch summary",
        f"series={nseries}, constituents nNR={nNR}, nR={nR}, nI={nI}",
        f"method={method}, conf_int={conf_int}, white={white}",
        f"time: nobs={nt}, length={lor:.6g} days",
        f"lat={lat}, constit={constit!s}, trend={trend}",
        f"nodal={nodal!s}, phase={phase!s}, gpu={gpu}",
    ]
    return "\n".join(lines)


def summary(coef, series=0, print=True):  # noqa: A002
    """
    Formatted constituent table (RunTimeDisp-style).

    For batch results from :func:`solve_many`, ``series`` selects the column.
    Returns the text; prints it when ``print`` is True.
    """
    names = np.asarray(coef["name"], dtype=object)
    frq = np.asarray(coef["aux"]["frq"], dtype=float)
    twodim = coef["aux"].get("twodim")
    if twodim is None and "opt" in coef["aux"]:
        twodim = coef["aux"]["opt"].get("twodim", False)
    twodim = bool(twodim)

    def _col(key):
        if key not in coef:
            return None
        val = np.asarray(coef[key])
        if val.ndim > 1:
            return val[:, series]
        return val

    if twodim:
        headers = ["name", "frq", "Lsmaj", "Lsmin", "theta", "g"]
        for extra in ("Lsmaj_ci", "Lsmin_ci", "theta_ci", "g_ci", "SNR", "PE"):
            if extra in coef:
                headers.append(extra)
    else:
        headers = ["name", "frq", "A", "g"]
        for extra in ("A_ci", "g_ci", "SNR", "PE"):
            if extra in coef:
                headers.append(extra)

    rows = []
    for i, nm in enumerate(names):
        row = [str(nm).strip(), f"{frq[i]:.6f}"]
        for h in headers[2:]:
            col = _col(h)
            if col is None:
                continue
            v = col[i]
            if h in ("SNR", "PE"):
                row.append(f"{v:.3f}")
            elif h in ("A", "Lsmaj", "Lsmin") or h.endswith("_ci"):
                row.append(f"{v:.4f}")
            elif h in ("g", "theta"):
                row.append(f"{v:.2f}")
            else:
                row.append(f"{v!s}")
        rows.append(row)

    widths = [len(h) for h in headers]
    for row in rows:
        for j, cell in enumerate(row):
            widths[j] = max(widths[j], len(cell))

    fmt = "  ".join(f"{{:{w}s}}" for w in widths)
    sep = ["-" * w for w in widths]
    out_lines = [fmt.format(*headers), fmt.format(*sep)]
    for row in rows:
        out_lines.append(fmt.format(*row))
    text = "\n".join(out_lines) + "\n"

    if print:
        print(text, end="")
    return text


def _PE(coef):
    """
    Return the energy percentage for each constituent.
    """
    E, _ = energy_noise(np, "Lsmaj" in coef, coef)
    return (100 / np.sum(E)) * E


def _SNR(coef):
    """
    Return the signal-to-noise ratio for each constituent.
    """
    E, N = energy_noise(np, "Lsmaj" in coef, coef)
    return E / N


def ut_diagn(coef):
    """
    Add to coef the names, PE, and SNR, *always* sorted by energy.

    To be eliminated...
    """
    coef["diagn"] = {}
    PE = _PE(coef)
    SNR = _SNR(coef)
    indPE = PE.argsort()[::-1]

    coef["diagn"]["name"] = coef["name"][indPE]
    coef["diagn"]["PE"] = PE[indPE]
    coef["diagn"]["SNR"] = SNR[indPE]

    return coef
