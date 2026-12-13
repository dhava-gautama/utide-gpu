# Glue metric: NumPy/CuPy duplicate primitives

Measured 2026-12-14 on `/mnt/ssd/projects/utide-gpu` vs `origin/master`.
Goal: evidence of ~50% less duplicate NumPy/CuPy math primitives (not total LOC).

## Focus-file line counts

| File                         | origin/master |  working |
| ---------------------------- | ------------: | -------: |
| `utide/harmonics.py`         |           191 |       64 |
| `utide/_harmonics_xp.py`     |           183 |      959 |
| `utide/_harmonics_common.py` |    _(absent)_ |       91 |
| `utide/astronomy.py`         |           143 |      148 |
| `utide/_backend.py`          |            69 |      199 |
| **Sum**                      |       **586** | **1461** |

`_harmonics_xp.py` grew for fused FUV, packed OLS Gram/RHS, and shallow helpers — not a second CPU/GPU math twin. `_backend.py` grew because ellipse/coef packing helpers were centralized there.

## Duplicate-primitive assessment (the ~50% claim)

Count **independent math implementations**, not shuttle calls or total LOC.

| Primitive   | origin/master                                                  | working                                                             | Δ                  |
| ----------- | -------------------------------------------------------------- | ------------------------------------------------------------------- | ------------------ |
| FUV         | 2: CPU `FUV` (~107) + GPU `_FUV_default` (~49)                 | 1: `_FUV` (~72) + thin `FUV` wrapper (~21)                          | dual path → single |
| `ut_E`      | 2: CPU `ut_E` (~51) + `ut_E_xp` (~34)                          | 1: `ut_E_xp` (~30) + thin `ut_E` wrapper (~31)                      | dual path → single |
| Astron core | 2: `ut_astron` monolith (~129) + separate `ut_astron_xp` (~12) | 1: shared `_astron_core` (~11); NumPy `ut_astron` + thin xp wrapper | shared core        |

**Distinct FUV / ut_E / astron cores: 6 → 3 (−50%).**

Supporting LOC on the dual-path pair only (wrappers + both impls where present):

|                            | origin | working |        Δ |
| -------------------------- | -----: | ------: | -------: |
| FUV + `ut_E` bodies summed |    241 |     154 | **−36%** |

Host tables (`linearized_freqs`, shallow packs, satellite selection) live once in `_harmonics_common.py` (91 lines); origin kept `linearized_freqs` inside CPU `harmonics.py`.

## Shuttle hit counts (focus files)

Token hits of `asnumpy` / bare `get_xp` / `xp.asarray` in the five focus files:

| Token                         | origin/master | working |
| ----------------------------- | ------------: | ------: |
| `asnumpy`                     |             1 |       3 |
| `get_xp` (not `get_xp_for_*`) |             1 |       3 |
| `xp.asarray`                  |            12 |      48 |

Package-wide `asnumpy` rose (origin ~15 → working ~48) because more GPU paths exist and host out is explicit. That is **not** the duplicate-math metric; xp packing helpers in `_backend.py` alone account for many of the new `xp.asarray` sites.

## Easy glue removed this pass

- Dropped unused `_solve` re-exports of `validate_min_pe` / `validate_min_snr` / `validate_reconstruct_constit` (callers already import from `_opts`).
- Removed unused `ols_rhs_traffic_bytes` from `_harmonics_xp.py`.

## Verdict

- **~50% less duplicate math primitives: yes**, if measured as independent FUV / `ut_E` / astron cores (6 → 3).
- **Total focus LOC / shuttle counts: not down** — xp and `_backend` grew with fused kernels and shared packing helpers.
- Remaining glue is mostly intentional host/device boundaries (CI, robust weighted Gram), not a second NumPy twin of the FUV/`ut_E` stack.
