"""
Backend-agnostic (NumPy or CuPy) implementation of the complex exponential
basis ``ut_E`` and its nodal/satellite + astronomical-argument helpers.

The CPU (``xp=numpy``) path reproduces :func:`utide.harmonics.ut_E` to machine
precision; the GPU (``xp=cupy``) path runs the same math on the device. This is
where UTide spends the large majority of ``solve`` time, so it is the primary
target for acceleration.

Shared host tables live in :mod:`utide._harmonics_common`; :mod:`utide.harmonics`
is a thin NumPy wrapper around this module. Astronomical arguments use
:func:`utide.astronomy._astron_core` (``ut_astron_xp`` here; ``ut_astron`` adds
derivatives on the host for :func:`linearized_freqs`).

All ``ngflgs`` combinations used by ``harmonics.FUV`` are implemented here.
"""

import numpy as np

from ._harmonics_common import (
    linearized_freqs,
    satellite_selection_matrix,
    shallow_gather_pack,
)
from ._ut_constants import ut_constants
from .astronomy import _DATEN, _astron_core
from .astronomy import _coefs as _coefs_np

const = ut_constants.const
sat = ut_constants.sat

# Fused FUV: one thread per time, CSR satellites for selected constituents.
# NumPy never compiles this; CuPy RawKernel is created on first GPU use.
_FUV_FUSED_SRC = r"""
extern "C" __global__
void fuv_selected_kernel(
    const double* t, int nt,
    const double* coefs, double daten,
    const double* doodson, const double* semi,
    const double* deldood, const double* phcorr, const double* rr,
    const int* sat_ptr, const int* sat_idx, int nc,
    double* F, double* U, double* V)
{
    const double twopi = 6.28318530717958647692;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < nt;
         i += blockDim.x * gridDim.x) {
        double jd = t[i];
        double d = jd - daten;
        double D = d / 10000.0;
        double args[4] = {1.0, d, D * D, D * D * D};
        double astro[6];
        for (int r = 0; r < 5; ++r) {
            double s = 0.0;
            s += coefs[r * 4 + 0] * args[0];
            s += coefs[r * 4 + 1] * args[1];
            s += coefs[r * 4 + 2] * args[2];
            s += coefs[r * 4 + 3] * args[3];
            astro[r + 1] = fmod(s / 360.0, 1.0);
        }
        astro[0] = (jd - floor(jd)) + astro[2] - astro[1];
        for (int c = 0; c < nc; ++c) {
            double Vr = semi[c];
            Vr += doodson[c * 6 + 0] * astro[0];
            Vr += doodson[c * 6 + 1] * astro[1];
            Vr += doodson[c * 6 + 2] * astro[2];
            Vr += doodson[c * 6 + 3] * astro[3];
            Vr += doodson[c * 6 + 4] * astro[4];
            Vr += doodson[c * 6 + 5] * astro[5];
            Vr = fmod(Vr, 1.0);
            double re = 1.0;
            double im = 0.0;
            int p0 = sat_ptr[c];
            int p1 = sat_ptr[c + 1];
            for (int p = p0; p < p1; ++p) {
                int sidx = sat_idx[p];
                double uu = phcorr[sidx];
                uu += deldood[sidx * 3 + 0] * astro[3];
                uu += deldood[sidx * 3 + 1] * astro[4];
                uu += deldood[sidx * 3 + 2] * astro[5];
                uu = fmod(uu, 1.0);
                double ang = twopi * uu;
                double rrs = rr[sidx];
                re += rrs * cos(ang);
                im += rrs * sin(ang);
            }
            double Fv = hypot(re, im);
            double Uv = atan2(im, re) / twopi;
            int o = i * nc + c;
            F[o] = Fv;
            U[o] = Uv;
            V[o] = Vr;
        }
    }
}
"""

_fuv_kernel = None
_fuv_gram_kernel = None
_ols_rhs_kernel = None

# Gram/rhs from packed FUV without writing (nt x nc) E. E = Fc * exp(2πi V)
# with Fc the satellite sum (equals F exp(2πi U)). MAX_NC=16; larger nc tiles.
_FUV_GRAM_SRC = r"""
__device__ __forceinline__ void gram_load_e(
    int r, int idx, int nc, int include_mean, int ld,
    const double* Er, const double* Ei, const double* sh_tau,
    double &re, double &im)
{
    if (idx < nc) {
        re = Er[r * ld + idx];
        im = Ei[r * ld + idx];
    } else if (idx < 2 * nc) {
        re = Er[r * ld + (idx - nc)];
        im = -Ei[r * ld + (idx - nc)];
    } else if (include_mean && idx == 2 * nc) {
        re = 1.0;
        im = 0.0;
    } else {
        re = sh_tau[r];
        im = 0.0;
    }
}

extern "C" __global__
void fuv_gram_kernel(
    const double* t, int nt,
    const double* coefs, double daten,
    const double* doodson, const double* semi,
    const double* deldood, const double* phcorr, const double* rr,
    const int* sat_ptr, const int* sat_idx, int nc,
    const double* x_re, const double* x_im, int x_complex,
    const double* tau, int include_mean, int has_trend,
    double* G_re, double* G_im, double* rhs_re, double* rhs_im,
    double* E_re, double* E_im)
{
    const double twopi = 6.28318530717958647692;
    const int MAX_TH = 128;
    const int LD = 16;
    __shared__ double Er[128 * 16];
    __shared__ double Ei[128 * 16];
    __shared__ double sh_tau[128];
    __shared__ double sh_xr[128];
    __shared__ double sh_xi[128];

    const int th = (int)threadIdx.x;
    const int nm = 2 * nc + include_mean + has_trend;
    const int n_pairs = nm * nm;
    const int bd = (int)blockDim.x;

    for (int base = (int)blockIdx.x * MAX_TH; base < nt;
         base += (int)gridDim.x * MAX_TH) {
        int n_live = nt - base;
        if (n_live > MAX_TH) n_live = MAX_TH;
        if (th < n_live) {
            int i = base + th;
            double jd = t[i];
            double d = jd - daten;
            double D = d / 10000.0;
            double args[4] = {1.0, d, D * D, D * D * D};
            double astro[6];
            for (int row = 0; row < 5; ++row) {
                double s = 0.0;
                s += coefs[row * 4 + 0] * args[0];
                s += coefs[row * 4 + 1] * args[1];
                s += coefs[row * 4 + 2] * args[2];
                s += coefs[row * 4 + 3] * args[3];
                astro[row + 1] = fmod(s / 360.0, 1.0);
            }
            astro[0] = (jd - floor(jd)) + astro[2] - astro[1];
            for (int c = 0; c < nc; ++c) {
                double Vr = semi[c];
                Vr += doodson[c * 6 + 0] * astro[0];
                Vr += doodson[c * 6 + 1] * astro[1];
                Vr += doodson[c * 6 + 2] * astro[2];
                Vr += doodson[c * 6 + 3] * astro[3];
                Vr += doodson[c * 6 + 4] * astro[4];
                Vr += doodson[c * 6 + 5] * astro[5];
                Vr = fmod(Vr, 1.0);
                double re = 1.0;
                double im = 0.0;
                int p0 = sat_ptr[c];
                int p1 = sat_ptr[c + 1];
                for (int p = p0; p < p1; ++p) {
                    int sidx = sat_idx[p];
                    double uu = phcorr[sidx];
                    uu += deldood[sidx * 3 + 0] * astro[3];
                    uu += deldood[sidx * 3 + 1] * astro[4];
                    uu += deldood[sidx * 3 + 2] * astro[5];
                    uu = fmod(uu, 1.0);
                    double ang = twopi * uu;
                    double rrs = rr[sidx];
                    re += rrs * cos(ang);
                    im += rrs * sin(ang);
                }
                double cang, sang;
                sincos(twopi * Vr, &sang, &cang);
                double er = re * cang - im * sang;
                double ei = re * sang + im * cang;
                Er[th * LD + c] = er;
                Ei[th * LD + c] = ei;
                E_re[i * nc + c] = er;
                E_im[i * nc + c] = ei;
            }
            sh_tau[th] = has_trend ? tau[i] : 0.0;
            sh_xr[th] = x_re[i];
            sh_xi[th] = x_complex ? x_im[i] : 0.0;
        }
        __syncthreads();
        for (int p = th; p < n_pairs; p += bd) {
            int j = p / nm;
            int k = p - j * nm;
            double sre = 0.0, sim = 0.0;
            for (int r = 0; r < n_live; ++r) {
                double jr, ji, kr, ki;
                gram_load_e(r, j, nc, include_mean, LD, Er, Ei, sh_tau, jr, ji);
                gram_load_e(r, k, nc, include_mean, LD, Er, Ei, sh_tau, kr, ki);
                sre += jr * kr + ji * ki;
                sim += jr * ki - ji * kr;
            }
            atomicAdd(G_re + p, sre);
            atomicAdd(G_im + p, sim);
        }
        for (int j = th; j < nm; j += bd) {
            double rre = 0.0, rim = 0.0;
            for (int r = 0; r < n_live; ++r) {
                double jr, ji;
                gram_load_e(r, j, nc, include_mean, LD, Er, Ei, sh_tau, jr, ji);
                rre += jr * sh_xr[r] + ji * sh_xi[r];
                rim += jr * sh_xi[r] - ji * sh_xr[r];
            }
            atomicAdd(rhs_re + j, rre);
            atomicAdd(rhs_im + j, rim);
        }
        __syncthreads();
    }
}
"""


class _Pack:
    """Compact satellite + Doodson tables for a constituent index tuple."""


class _Tables:
    """Constant tables transferred to the chosen backend once."""

    def __init__(self, xp):
        self.xp = xp
        self.deldood = xp.asarray(sat.deldood)
        self.phcorr = xp.asarray(sat.phcorr)
        self.amprat = xp.asarray(sat.amprat)
        self.ilatfac = xp.asarray(sat.ilatfac)
        self.doodson = xp.asarray(const.doodson)
        self.semi = xp.asarray(const.semi)
        self.coefs = xp.asarray(_coefs_np)
        sh_k, sh_j, sh_coef, sh_acoef = shallow_gather_pack()
        self.sh_k_host = sh_k
        self.sh_j_host = sh_j
        self.sh_coef_host = sh_coef
        self.sh_acoef_host = sh_acoef
        self.sh_k = xp.asarray(sh_k)
        self.sh_j = xp.asarray(sh_j)
        self.sh_coef = xp.asarray(sh_coef)
        self.sh_acoef = xp.asarray(sh_acoef)
        self.sh_coef32 = self.sh_coef.astype(xp.float32)
        self.sh_acoef32 = self.sh_acoef.astype(xp.float32)
        satsel, nfreq = satellite_selection_matrix()
        self.satsel_host = np.asarray(satsel, dtype=np.float64)
        self.satsel = xp.asarray(satsel)
        self.satsel32 = self.satsel.astype(xp.float32)
        self.nfreq = nfreq
        self.doodson_host = np.asarray(const.doodson, dtype=np.float64)
        self.semi_host = np.asarray(const.semi, dtype=np.float64)
        self.deldood_host = np.asarray(sat.deldood, dtype=np.float64)
        self.phcorr_host = np.asarray(sat.phcorr, dtype=np.float64)
        self.amprat_host = np.asarray(sat.amprat, dtype=np.float64)
        self.ilatfac_host = np.asarray(sat.ilatfac)
        self._pack_cache = {}


# One cached table set per backend module (numpy / cupy).
_table_cache = {}


def get_tables(xp):
    key = xp.__name__
    tab = _table_cache.get(key)
    if tab is None:
        tab = _Tables(xp)
        _table_cache[key] = tab
    return tab


def ut_astron_xp(xp, jd, tab):
    return _astron_core(xp, jd, tab.coefs)


def _to_host_int(lind):
    return np.atleast_1d(np.asarray(lind)).astype(int)


def _amprat_from(xp, amprat, ilatfac, lat):
    if abs(lat) < 5:
        lat = np.sign(lat) * 5
    slat = np.sin(np.deg2rad(lat))
    rr = amprat
    rr = xp.where(ilatfac == 1, rr * 0.36309 * (1.0 - 5.0 * slat**2) / slat, rr)
    return xp.where(ilatfac == 2, rr * 2.59808 * slat, rr)


def _tables_pack(tab, lind_h):
    """Device tables for ``lind_h`` only (drop unused satellites)."""
    lind_h = np.atleast_1d(np.asarray(lind_h, dtype=int)).ravel()
    key = tuple(int(i) for i in lind_h)
    cached = tab._pack_cache.get(key)
    if cached is not None:
        return cached
    xp = tab.xp
    satsel_h = tab.satsel_host[lind_h]
    used = np.flatnonzero(satsel_h.any(axis=0))
    satsel_c = np.ascontiguousarray(satsel_h[:, used])
    p = _Pack()
    p.nc = int(lind_h.size)
    p.satsel = xp.asarray(satsel_c)
    p.satsel32 = p.satsel.astype(xp.float32)
    p.deldood = xp.asarray(tab.deldood_host[used], dtype=xp.float64)
    p.phcorr = xp.asarray(tab.phcorr_host[used], dtype=xp.float64)
    p.amprat = xp.asarray(tab.amprat_host[used], dtype=xp.float64)
    p.ilatfac = xp.asarray(tab.ilatfac_host[used])
    p.doodson = xp.asarray(tab.doodson_host[lind_h], dtype=xp.float64)
    p.semi = xp.asarray(tab.semi_host[lind_h], dtype=xp.float64)
    counts = np.count_nonzero(satsel_c, axis=1).astype(np.int32)
    sat_ptr = np.zeros(p.nc + 1, dtype=np.int32)
    sat_ptr[1:] = np.cumsum(counts)
    nnz = int(sat_ptr[-1])
    sat_idx = np.empty(nnz, dtype=np.int32)
    for i in range(p.nc):
        sat_idx[sat_ptr[i] : sat_ptr[i + 1]] = np.flatnonzero(satsel_c[i])
    p.sat_ptr = xp.asarray(sat_ptr)
    p.sat_idx = xp.asarray(sat_idx if nnz else np.zeros(1, dtype=np.int32))
    p.nsat = int(used.size)
    tab._pack_cache[key] = p
    return p


def _lind_with_parents(lind_h, tab):
    """Selected indices plus shallow-parent rows that are not already selected."""
    lind_h = np.atleast_1d(np.asarray(lind_h, dtype=int)).ravel()
    if not np.isin(lind_h, tab.sh_k_host).any():
        return lind_h, False
    k_to_row = {int(k): i for i, k in enumerate(tab.sh_k_host)}
    have = {int(x) for x in lind_h}
    extra = []
    for k in lind_h:
        row = k_to_row.get(int(k))
        if row is None:
            continue
        ac = tab.sh_acoef_host[row]
        js = tab.sh_j_host[row]
        for j, a in zip(js, ac, strict=False):
            if a != 0:
                ji = int(j)
                if ji not in have:
                    extra.append(ji)
                    have.add(ji)
    if not extra:
        return lind_h, True
    return np.concatenate([lind_h, np.asarray(extra, dtype=int)]), True


def _apply_shallow_selected(xp, tab, lind_h, need_h, F, U, V):
    """Overwrite shallow columns; parents are never themselves shallow."""
    nc = int(np.atleast_1d(lind_h).size)
    k_to_col = {int(k): i for i, k in enumerate(np.atleast_1d(need_h))}
    k_to_row = {int(k): i for i, k in enumerate(tab.sh_k_host)}
    for j, k in enumerate(np.atleast_1d(lind_h)):
        row = k_to_row.get(int(k))
        if row is None:
            continue
        acoef = tab.sh_acoef_host[row]
        coef = tab.sh_coef_host[row]
        js = tab.sh_j_host[row]
        valid = acoef != 0
        acoef = acoef[valid]
        coef = coef[valid]
        js = js[valid]
        pcols = [k_to_col[int(p)] for p in js]
        ac_x = xp.asarray(acoef)
        coef_x = xp.asarray(coef)
        if F is not None:
            F[:, j] = xp.prod(F[:, pcols] ** ac_x, axis=1)
            U[:, j] = U[:, pcols] @ coef_x
        if V is not None:
            V[:, j] = V[:, pcols] @ coef_x
    if F is not None:
        F = F[:, :nc]
        U = U[:, :nc]
    if V is not None:
        V = V[:, :nc]
    return F, U, V


def _get_fuv_kernel():
    global _fuv_kernel
    if _fuv_kernel is None:
        import cupy as cp

        _fuv_kernel = cp.RawKernel(_FUV_FUSED_SRC, "fuv_selected_kernel")
    return _fuv_kernel


def _get_fuv_gram_kernel():
    global _fuv_gram_kernel
    if _fuv_gram_kernel is None:
        import cupy as cp

        _fuv_gram_kernel = cp.RawKernel(_FUV_GRAM_SRC, "fuv_gram_kernel")
    return _fuv_gram_kernel


def _eval_fuv_fused(xp, tt, lat, tab, pack):
    """CuPy fused F/U/V (nt, nc). None if this backend/shape should use GEMM."""
    if xp.__name__ != "cupy" or pack.nsat == 0 or pack.nc == 0:
        return None
    ntt = int(tt.size)
    if ntt <= 1:
        return None
    tt = xp.ascontiguousarray(tt, dtype=xp.float64)
    rr = xp.ascontiguousarray(
        _amprat_from(xp, pack.amprat, pack.ilatfac, lat),
        dtype=xp.float64,
    )
    F = xp.empty((ntt, pack.nc), dtype=xp.float64)
    U = xp.empty_like(F)
    V = xp.empty_like(F)
    threads = 128
    blocks = int(min(2048, (ntt + threads - 1) // threads))
    _get_fuv_kernel()(
        (blocks,),
        (threads,),
        (
            tt,
            np.int32(ntt),
            xp.ascontiguousarray(tab.coefs, dtype=xp.float64),
            np.float64(_DATEN),
            xp.ascontiguousarray(pack.doodson, dtype=xp.float64),
            xp.ascontiguousarray(pack.semi, dtype=xp.float64),
            xp.ascontiguousarray(pack.deldood, dtype=xp.float64),
            xp.ascontiguousarray(pack.phcorr, dtype=xp.float64),
            rr,
            pack.sat_ptr,
            pack.sat_idx,
            np.int32(pack.nc),
            F,
            U,
            V,
        ),
    )
    return F, U, V


def _eval_fuv_gemm(xp, tt, lat, tab, pack, single, want_f, want_v):
    """Packed satellite GEMM + Doodson V; shapes (nt, nc)."""
    astro = ut_astron_xp(xp, tt, tab)
    ntt = int(astro.shape[1])
    nc = pack.nc
    F = U = V = None
    if want_f:
        rr = _amprat_from(xp, pack.amprat, pack.ilatfac, lat)
        uu = pack.deldood @ astro[3:6, :] + pack.phcorr[:, None]
        uu = xp.fmod(uu, 1)
        mat = rr[:, None] * xp.exp(1j * 2 * np.pi * uu)
        if single:
            mat = mat.astype(xp.complex64)
            Fc = 1.0 + pack.satsel32 @ mat
            F = xp.abs(Fc).astype(xp.float32)
            U = (xp.angle(Fc) / (2 * np.pi)).astype(xp.float32)
        else:
            Fc = 1.0 + pack.satsel @ mat
            F = xp.abs(Fc)
            U = xp.angle(Fc) / (2 * np.pi)
        F = F.T
        U = U.T
        if ntt == 1 and F.ndim == 1:
            F = F.reshape(1, nc)
            U = U.reshape(1, nc)
    if want_v:
        V = pack.doodson @ astro + pack.semi[:, None]
        V = xp.fmod(V, 1).T
        if ntt == 1 and V.ndim == 1:
            V = V.reshape(1, nc)
    return F, U, V


def _eval_fuv(xp, tt, lat, tab, pack, single, want_f=True, want_v=True):
    if want_f and want_v and not single:
        fused = _eval_fuv_fused(xp, tt, lat, tab, pack)
        if fused is not None:
            return fused
    return _eval_fuv_gemm(xp, tt, lat, tab, pack, single, want_f, want_v)


_FUV_GRAM_MAX_NC = 16
_FUV_GRAM_TILE = 4096

# Packed E is (n, nt) C-contiguous real/imag so GEMV/rhs is row-contiguous.
# Interleaved (nt, n) complex is the wrong layout for E^H x (strided columns + conj copy).
_OLS_RHS_SRC = r"""
extern "C" __global__
void ols_rhs_real_kernel(
    const double* __restrict__ Er, const double* __restrict__ Ei,
    const double* __restrict__ x, const double* __restrict__ tau,
    int nt, int n, int include_mean, int has_trend,
    double* __restrict__ rhs_re, double* __restrict__ rhs_im)
{
    double acc_r[16];
    double acc_i[16];
#pragma unroll
    for (int c = 0; c < 16; ++c) {
        acc_r[c] = 0.0;
        acc_i[c] = 0.0;
    }
    double sumx = 0.0;
    double sumtx = 0.0;
    const int stride = (int)gridDim.x * (int)blockDim.x;
    for (int t = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
         t < nt; t += stride) {
        double xt = x[t];
        sumx += xt;
        if (has_trend) {
            sumtx += tau[t] * xt;
        }
#pragma unroll
        for (int c = 0; c < 16; ++c) {
            if (c >= n) {
                break;
            }
            int idx = c * nt + t;
            acc_r[c] += Er[idx] * xt;
            acc_i[c] += Ei[idx] * xt;
        }
    }
    const unsigned mask = 0xffffffffu;
    for (int c = 0; c < n; ++c) {
        double vr = acc_r[c];
        double vi = acc_i[c];
        for (int off = 16; off > 0; off >>= 1) {
            vr += __shfl_down_sync(mask, vr, off);
            vi += __shfl_down_sync(mask, vi, off);
        }
        if ((threadIdx.x & 31) == 0) {
            atomicAdd(rhs_re + c, vr);
            atomicAdd(rhs_im + c, -vi);
            atomicAdd(rhs_re + n + c, vr);
            atomicAdd(rhs_im + n + c, vi);
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        sumx += __shfl_down_sync(mask, sumx, off);
        sumtx += __shfl_down_sync(mask, sumtx, off);
    }
    if ((threadIdx.x & 31) == 0) {
        int col = 2 * n;
        if (include_mean) {
            atomicAdd(rhs_re + col, sumx);
            col += 1;
        }
        if (has_trend) {
            atomicAdd(rhs_re + col, sumtx);
        }
    }
}
"""


def _get_ols_rhs_kernel():
    global _ols_rhs_kernel
    if _ols_rhs_kernel is None:
        import cupy as cp

        _ols_rhs_kernel = cp.RawKernel(_OLS_RHS_SRC, "ols_rhs_real_kernel")
    return _ols_rhs_kernel


def _ols_rhs_launch_cfg(nt):
    threads = 256
    blocks = int(max(1, min(128, (int(nt) + threads - 1) // threads)))
    return blocks, threads


def ut_ols_rhs_launch(
    Er,
    Ei,
    x,
    tau,
    include_mean,
    has_trend,
    rhs_re,
    rhs_im,
    stream=None,
):
    """Launch packed real-X rhs into preallocated ``rhs_re``/``rhs_im`` (caller zeros them)."""
    n = int(Er.shape[0])
    nt = int(Er.shape[1])
    blocks, threads = _ols_rhs_launch_cfg(nt)
    dummy = tau if tau is not None else x
    kw = {}
    if stream is not None:
        kw["stream"] = stream
    _get_ols_rhs_kernel()(
        (blocks,),
        (threads,),
        (
            Er,
            Ei,
            x,
            dummy,
            np.int32(nt),
            np.int32(n),
            np.int32(int(bool(include_mean))),
            np.int32(int(bool(has_trend))),
            rhs_re,
            rhs_im,
        ),
        **kw,
    )


def ut_ols_rhs_packed_xp(xp, Er, Ei, X, trend_col=None, include_mean=True):
    """``B^H X`` from packed ``E`` real/imag ``(n, nt)``. Real ``X`` uses one fused kernel."""
    n, nt = int(Er.shape[0]), int(Er.shape[1])
    Xc = xp.asarray(X)
    one_d = Xc.ndim == 1
    if one_d:
        Xv = Xc.reshape(-1)
        n_rhs = 1
    else:
        Xv = Xc
        n_rhs = int(Xc.shape[1])
    include_mean = int(bool(include_mean))
    has_trend = trend_col is not None
    n_extra = include_mean + int(has_trend)
    nm = 2 * n + n_extra
    x_complex = bool(np.issubdtype(np.dtype(Xc.dtype), np.complexfloating))
    use_kernel = (
        xp.__name__ == "cupy"
        and one_d
        and not x_complex
        and 0 < n <= _FUV_GRAM_MAX_NC
        and int(Xv.shape[0]) == nt
    )
    if use_kernel:
        x_re = xp.ascontiguousarray(Xv, dtype=xp.float64)
        tau = (
            xp.ascontiguousarray(xp.reshape(trend_col, (nt,)), dtype=xp.float64)
            if has_trend
            else x_re
        )
        rhs_re = xp.zeros((nm,), dtype=xp.float64)
        rhs_im = xp.zeros((nm,), dtype=xp.float64)
        Er_c = xp.ascontiguousarray(Er, dtype=xp.float64)
        Ei_c = xp.ascontiguousarray(Ei, dtype=xp.float64)
        ut_ols_rhs_launch(
            Er_c,
            Ei_c,
            x_re,
            tau,
            include_mean,
            has_trend,
            rhs_re,
            rhs_im,
        )
        rhs = rhs_re + 1j * rhs_im
        return rhs

    if x_complex:
        Xr = xp.real(Xv)
        Xi = xp.imag(Xv)
        er_xr = Er @ Xr
        er_xi = Er @ Xi
        ei_xr = Ei @ Xr
        ei_xi = Ei @ Xi
        eh = (er_xr + ei_xi) + 1j * (er_xi - ei_xr)
        et = (er_xr - ei_xi) + 1j * (er_xi + ei_xr)
        xsum = Xr.sum(axis=0) + 1j * Xi.sum(axis=0)
    else:
        Xr = Xv.astype(Er.dtype, copy=False)
        er_xr = Er @ Xr
        ei_xr = Ei @ Xr
        eh = er_xr - 1j * ei_xr
        et = er_xr + 1j * ei_xr
        xsum = Xr.sum(axis=0)
    rhs = xp.empty((nm,) if one_d else (nm, n_rhs), dtype=xp.complex128)
    rhs[:n] = eh
    rhs[n : 2 * n] = et
    col = 2 * n
    if include_mean:
        rhs[col] = xsum
        col += 1
    if has_trend:
        tau = xp.reshape(trend_col, (nt,)).astype(Er.dtype, copy=False)
        if x_complex:
            rhs[col] = (tau @ Xr) + 1j * (tau @ Xi)
        else:
            rhs[col] = tau @ Xr
    return rhs


def ut_ols_gram_rhs_xp(
    xp,
    t,
    tref,
    frq,
    lind,
    lat,
    ngflgs,
    X,
    trend_col=None,
    include_mean=True,
    precision="double",
    tab=None,
):
    """Complete-OLS Gram/rhs on GPU without a full E, or ``None`` (use ``ut_E``).

    Fused packed-FUV kernel when nodal+Greenwich are time-varying, double
    precision, no shallow parents, ``nc<=16``. Otherwise streams tiles of ``E``.
    NumPy returns ``None`` so the CPU path never compiles CUDA.
    """
    if xp.__name__ != "cupy" or precision == "single":
        return None
    t = xp.atleast_1d(t).astype(xp.float64).ravel()
    nt = int(t.size)
    if nt <= 1:
        return None
    if tab is None:
        tab = get_tables(xp)
    lind_h = _to_host_int(lind)
    nc = int(lind_h.size)
    need_h, has_shallow = _lind_with_parents(lind_h, tab)
    include_mean = int(bool(include_mean))
    has_trend = trend_col is not None
    Xc = xp.asarray(X)
    one_d = Xc.ndim == 1
    n_rhs = 1 if one_d else int(Xc.shape[1])
    if one_d:
        Xc = Xc.reshape(-1)
    x_complex = int(np.issubdtype(np.dtype(Xc.dtype), np.complexfloating))
    if x_complex:
        Xc = xp.ascontiguousarray(Xc, dtype=xp.complex128)
        x_re = xp.ascontiguousarray(Xc.real)
        x_im = xp.ascontiguousarray(Xc.imag)
    else:
        x_re = xp.ascontiguousarray(Xc, dtype=xp.float64)
        x_im = xp.zeros(1, dtype=xp.float64)
    tau = (
        xp.ascontiguousarray(xp.reshape(trend_col, (nt,)), dtype=xp.float64)
        if has_trend
        else xp.zeros(1, dtype=xp.float64)
    )

    nodal_off = bool(ngflgs[1])
    gwch_off = bool(ngflgs[3])
    nodal_lint = bool(ngflgs[0])
    gwch_lint = bool(ngflgs[2])
    can_fuse = (
        not nodal_off
        and not gwch_off
        and not nodal_lint
        and not gwch_lint
        and not has_shallow
        and 0 < nc <= _FUV_GRAM_MAX_NC
        and len(need_h) == nc
        and n_rhs == 1
    )
    if can_fuse:
        pack = _tables_pack(tab, need_h)
        rr = xp.ascontiguousarray(
            _amprat_from(xp, pack.amprat, pack.ilatfac, lat),
            dtype=xp.float64,
        )
        nm = 2 * nc + include_mean + int(has_trend)
        G_re = xp.zeros((nm, nm), dtype=xp.float64)
        G_im = xp.zeros((nm, nm), dtype=xp.float64)
        rhs_re = xp.zeros((nm,), dtype=xp.float64)
        rhs_im = xp.zeros((nm,), dtype=xp.float64)
        E_re = xp.empty((nt, nc), dtype=xp.float64)
        E_im = xp.empty((nt, nc), dtype=xp.float64)
        threads = 128
        blocks = int(min(2048, (nt + threads - 1) // threads))
        _get_fuv_gram_kernel()(
            (blocks,),
            (threads,),
            (
                xp.ascontiguousarray(t, dtype=xp.float64),
                np.int32(nt),
                xp.ascontiguousarray(tab.coefs, dtype=xp.float64),
                np.float64(_DATEN),
                xp.ascontiguousarray(pack.doodson, dtype=xp.float64),
                xp.ascontiguousarray(pack.semi, dtype=xp.float64),
                xp.ascontiguousarray(pack.deldood, dtype=xp.float64),
                xp.ascontiguousarray(pack.phcorr, dtype=xp.float64),
                rr,
                pack.sat_ptr,
                pack.sat_idx,
                np.int32(pack.nc),
                x_re,
                x_im,
                np.int32(x_complex),
                tau,
                np.int32(include_mean),
                np.int32(has_trend),
                G_re,
                G_im,
                rhs_re,
                rhs_im,
                E_re,
                E_im,
            ),
        )
        G = G_re + 1j * G_im
        G = 0.5 * (G + G.conj().T)
        rhs = rhs_re + 1j * rhs_im
        # Kernel writes (nt, nc) C-order; GEMV wants (nc, nt) C-contiguous rows.
        Er = xp.ascontiguousarray(E_re.T)
        Ei = xp.ascontiguousarray(E_im.T)
        if not one_d:
            rhs = rhs.reshape(-1, 1)
        return G, rhs, Er, Ei
    return None


def _as_nt(xp, arr, nt, nc):
    if arr is None:
        return None
    if int(arr.shape[0]) == nt:
        return arr
    return xp.broadcast_to(arr[0:1, :], (nt, nc))


def _FUV(xp, t, tref, lind, lat, tab, ngflgs, single=False):
    """Port of :func:`utide.harmonics.FUV` for arbitrary ``ngflgs``."""
    t = xp.atleast_1d(t).astype(float).ravel()
    nt = int(t.size)
    lind_h = _to_host_int(lind)
    nc = int(lind_h.size)
    need_h, has_shallow = _lind_with_parents(lind_h, tab)
    pack = _tables_pack(tab, need_h)
    real_dtype = xp.float32 if single else xp.float64
    nodal_off = bool(ngflgs[1])
    gwch_off = bool(ngflgs[3])
    nodal_lint = bool(ngflgs[0])
    gwch_lint = bool(ngflgs[2])

    def _tt(use_lint):
        return xp.asarray([tref], dtype=float) if use_lint else t

    def _finish_fu(F, U):
        if has_shallow:
            F, U, _ = _apply_shallow_selected(xp, tab, lind_h, need_h, F, U, None)
        else:
            F, U = F[:, :nc], U[:, :nc]
        if nodal_lint:
            F = _as_nt(xp, F, nt, nc)
            U = _as_nt(xp, U, nt, nc)
        return F, U

    def _finish_v(V):
        if has_shallow:
            _, _, V = _apply_shallow_selected(xp, tab, lind_h, need_h, None, None, V)
        else:
            V = V[:, :nc]
        return V

    if not nodal_off and not gwch_off and nodal_lint == gwch_lint:
        tt = _tt(nodal_lint)
        F, U, V = _eval_fuv(xp, tt, lat, tab, pack, single, want_f=True, want_v=True)
        if has_shallow:
            F, U, V = _apply_shallow_selected(xp, tab, lind_h, need_h, F, U, V)
        else:
            F, U, V = F[:, :nc], U[:, :nc], V[:, :nc]
        if nodal_lint:
            F = _as_nt(xp, F, nt, nc)
            U = _as_nt(xp, U, nt, nc)
        if gwch_lint:
            freq = xp.asarray(linearized_freqs(tref)[lind_h], dtype=float)
            V = _as_nt(xp, V, 1, nc)
            V = V + 24 * (t[:, None] - tref) * freq[None, :]
        return F, U, V

    if nodal_off:
        F = xp.ones((nt, nc), dtype=real_dtype)
        U = xp.zeros((nt, nc), dtype=real_dtype)
    else:
        tt = _tt(nodal_lint)
        F, U, _ = _eval_fuv(xp, tt, lat, tab, pack, single, want_f=True, want_v=False)
        F, U = _finish_fu(F, U)

    if gwch_off:
        freq = xp.asarray(linearized_freqs(tref)[lind_h], dtype=float)
        V = (24 * (t - tref))[:, None] * freq[None, :]
    else:
        tt = _tt(gwch_lint)
        _, _, V = _eval_fuv(xp, tt, lat, tab, pack, single, want_f=False, want_v=True)
        V = _finish_v(V)
        if gwch_lint:
            freq = xp.asarray(linearized_freqs(tref)[lind_h], dtype=float)
            V = _as_nt(xp, V, 1, nc)
            V = V + 24 * (t[:, None] - tref) * freq[None, :]
    return F, U, V


def gpu_supported(ngflgs):
    """True if harmonic basis for ``ngflgs`` has a GPU implementation."""
    _ = ngflgs
    return True


def _apply_prefilt(xp, E, frq, prefilt):
    """Scale columns of ``E`` by interpolated PreFilt transfer ``P(frq)``.

    Matches MATLAB ``ut_E``: ``interp1(prefilt.frq, prefilt.P, frq)``, then
    set out-of-``rng`` / non-finite samples to 1 (range checked on ``|P|``).
    """
    if prefilt is None or prefilt == [] or prefilt == ():
        return E
    from ._backend import asnumpy
    from .utilities import complex_interp

    frq_h = np.asarray(asnumpy(frq), dtype=float).ravel()
    p_frq = np.asarray(prefilt["frq"], dtype=float).ravel()
    p_P = np.asarray(prefilt["P"]).ravel()
    rng = np.asarray(prefilt["rng"], dtype=float).ravel()
    P = np.array(complex_interp(frq_h, p_frq, p_P), copy=True, subok=True)
    mag = np.abs(P)
    bad = (mag > float(rng.max())) | (mag < float(rng.min())) | ~np.isfinite(mag)
    if np.iscomplexobj(P):
        bad |= ~np.isfinite(P.real) | ~np.isfinite(P.imag)
    P[bad] = 1
    return E * xp.asarray(P, dtype=E.dtype)[None, :]


def ut_E_xp(
    xp,
    t,
    tref,
    frq,
    lind,
    lat,
    ngflgs,
    tab=None,
    precision="double",
    prefilt=None,
):
    """Complex exponential basis on the chosen backend (see module docstring).

    ``precision='single'`` uses the mixed-precision path (FP64 astronomical
    reduction, FP32 matmul/transcendentals) and returns a complex64 basis.

    ``prefilt`` is the optional MATLAB UTide ``PreFilt`` mapping (``P``,
    ``frq``, ``rng``); empty/None leaves the basis unchanged.
    """
    if tab is None:
        tab = get_tables(xp)
    single = precision == "single"
    t = xp.atleast_1d(t)
    frq = xp.atleast_1d(xp.asarray(frq))

    if ngflgs[1] and ngflgs[3]:
        # No nodal correction, raw (non-Greenwich) phase.
        V = (24 * (t - tref))[:, None] * frq[None, :]
        E = xp.exp(1j * V * 2 * np.pi)
        E = E.astype(xp.complex64) if single else E
        return _apply_prefilt(xp, E, frq, prefilt)

    F, U, V = _FUV(xp, t, tref, lind, lat, tab, ngflgs, single=single)
    if single:
        # Keep V (the phase) FP64 through the add, then store as complex64.
        phase = U + V.astype(xp.float32)
        E = (F * xp.exp(1j * 2 * np.pi * phase)).astype(xp.complex64)
    else:
        E = F * xp.exp(1j * (U + V) * 2 * np.pi)
    return _apply_prefilt(xp, E, frq, prefilt)
