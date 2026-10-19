"""Identification of the cell model from the five-pulse HPPC tests.

Each SOC level has five 10 s discharge pulses (0.5, 1, 2, 4, 6C) separated by 20 min rests. The logged file
holds only the pulses and rests; the 5 % or 10 % SOC steps between levels happen in gaps of the log, so SOC is
taken from the tester's Ah counter, which keeps counting through the gaps.

Unknowns at one temperature:
  per SOC level   R0 (ohmic), i0 (Butler-Volmer exchange current), R1, R2, dU (OCV offset, hysteresis)
  shared          tau1, tau2 (one fast and one slow relaxation for all levels)
Sharing the time constants is what makes the problem identifiable at 1 s logging: fitted level by level,
tau1 sat on its bound and tau2 wandered between 25 s and 700 s.

All levels are fitted together (least squares on every logged voltage, pulses and rests, in log-parameters).
The Jacobian is block-sparse (a level's residuals depend on its own five values and the two shared ones), so
finite differences are grouped through `jac_sparsity`.
Within a level the logging step is uniform (1.00 s +- 1 %), so the RC recursion uses the level's median step
and scipy.signal.lfilter; ecm.simulate uses the exact step-by-step update.
"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.signal import lfilter
from scipy.sparse import lil_matrix

from .data import Record
from .ecm import NAMES, ECMTable, bv_overpotential
from .ocv import OCV

LEVEL_NAMES = ("R0", "i0", "R1", "R2")


@dataclass
class LevelFit:
    soc: float
    temp_c: float
    params: dict
    du: float
    rmse_mv: float
    rmse_pulse_mv: float
    n: int
    at_bound: bool = False


@dataclass
class TempFit:
    temp_c: float
    tau1: float
    tau2: float
    levels: list
    rmse_mv: float
    rmse_pulse_mv: float
    pulse_rmse_by_crate_mv: dict
    nfev: int


def split_levels(rec: Record, gap_s: float = 60.0):
    """Index arrays, one per SOC level (first pulse to the end of the rest after the fifth pulse)."""
    on = rec.i > 0.05
    starts = np.flatnonzero(on[1:] & ~on[:-1]) + 1
    if on[0]:
        starts = np.r_[0, starts]
    levels, cur = [], [starts[0]]
    for a, b in zip(starts[:-1], starts[1:]):
        end_a = a + np.flatnonzero(~on[a:])[0]
        # a new level: the Ah counter moved (SOC step in a log gap) or the log jumped
        if abs(rec.ah[b] - rec.ah[end_a]) > 0.03 or np.max(np.diff(rec.t[end_a:b + 1])) > gap_s:
            levels.append(cur); cur = [b]
        else:
            cur.append(b)
    levels.append(cur)
    out = []
    for lv in levels:
        first = lv[0]
        j = lv[-1] + np.flatnonzero(~on[lv[-1]:])[0]
        while j + 1 < len(rec.t) and not on[j + 1] and rec.t[j + 1] - rec.t[j] < gap_s:
            j += 1
        out.append(np.arange(max(first - 3, 0), j + 1))
    return out


def _rc(i, a, R):
    # v[k+1] = a v[k] + (1 - a) R i[k],  v[0] = 0
    v = lfilter([0.0, (1.0 - a) * R], [1.0, -a], i)
    return v


def fit_temperature(rec: Record, ocv: OCV, capacity_ah: float, temp_c: float, min_soc: float = 0.03) -> TempFit:
    lv = [ix for ix in split_levels(rec)
          if np.sum(rec.i[ix] > 0.05) >= 30 and 1.0 + rec.ah[ix][0] / capacity_ah >= min_soc]
    L = len(lv)
    D = []
    for ix in lv:
        t = rec.t[ix]
        D.append(dict(i=rec.i[ix], v=rec.v[ix], u=ocv(1.0 + rec.ah[ix] / capacity_ah), T=rec.temp[ix],
                      dt=float(np.median(np.diff(t))), pulse=rec.i[ix] > 0.05,
                      z=float(np.median(1.0 + rec.ah[ix][rec.i[ix] > 0.05] / capacity_ah))))
    npar = 2 + 5 * L

    def unpack(th):
        tau1, tau2 = np.exp(th[:2])
        lev = th[2:].reshape(L, 5)
        return tau1, tau2, lev

    def res(th):
        tau1, tau2, lev = unpack(th)
        out = []
        for d, p in zip(D, lev):
            R0, i0, R1, R2 = np.exp(p[:4]); du = p[4]
            a1, a2 = np.exp(-d["dt"] / tau1), np.exp(-d["dt"] / tau2)
            vm = (d["u"] + du - d["i"] * R0 - bv_overpotential(d["i"], i0, d["T"])
                  - _rc(d["i"], a1, R1) - _rc(d["i"], a2, R2))
            out.append(vm - d["v"])
        return np.concatenate(out)

    rows = np.cumsum([0] + [len(d["i"]) for d in D])
    S = lil_matrix((rows[-1], npar), dtype=int)
    S[:, :2] = 1
    for a in range(L):
        S[rows[a]:rows[a + 1], 2 + 5 * a: 2 + 5 * (a + 1)] = 1
    x0 = np.r_[np.log([5.0, 200.0]), np.tile(np.r_[np.log([0.03, 5.0, 0.005, 0.02]), -0.07], L)]
    lb = np.r_[np.log([0.5, 20.0]), np.tile(np.r_[np.log([1e-3, 0.05, 1e-5, 1e-5]), -0.25], L)]
    ub = np.r_[np.log([20.0, 3000.0]), np.tile(np.r_[np.log([0.3, 500.0, 0.5, 0.5]), 0.1], L)]
    sol = least_squares(res, x0, bounds=(lb, ub), jac_sparsity=S, x_scale="jac", max_nfev=200)
    r = res(sol.x)
    tau1, tau2, lev = unpack(sol.x)
    levels, pulses = [], []
    for a, (d, p) in enumerate(zip(D, lev)):
        ra = r[rows[a]:rows[a + 1]]
        j = 2 + 5 * a
        # R0 within 5 % of its lower bound or R1/R2 of the upper one: not identifiable (deep discharge)
        hit = (sol.x[j] - lb[j] < 0.05) or (ub[j + 2] - sol.x[j + 2] < 0.05) or (ub[j + 3] - sol.x[j + 3] < 0.05)
        levels.append(LevelFit(d["z"], temp_c, dict(zip(LEVEL_NAMES, np.exp(p[:4]))), float(p[4]),
                               1e3 * float(np.sqrt(np.mean(ra ** 2))), 1e3 * float(np.sqrt(np.mean(ra[d["pulse"]] ** 2))),
                               len(ra), bool(hit)))
        pulses.append((d["i"][d["pulse"]], ra[d["pulse"]]))
    ip = np.concatenate([p[0] for p in pulses]); rp = np.concatenate([p[1] for p in pulses])
    crate = ip / capacity_ah
    by = {}
    for c in (0.5, 1, 2, 4, 6):
        m = np.abs(crate - c) < 0.25 * c
        if m.any():
            by[str(c)] = 1e3 * float(np.sqrt(np.mean(rp[m] ** 2)))
    pul = np.concatenate([d["pulse"] for d in D])
    return TempFit(temp_c, float(tau1), float(tau2), sorted(levels, key=lambda f: f.soc),
                   1e3 * float(np.sqrt(np.mean(r ** 2))), 1e3 * float(np.sqrt(np.mean(r[pul] ** 2))), by, int(sol.nfev))


def build_table(fits: dict, soc_grid=None) -> ECMTable:
    """Tables on a common SOC grid: each temperature's levels interpolated in SOC (log space for positive
    parameters) and held flat outside the fitted SOC range. Levels whose fit sits on a bound are left out."""
    temps = np.array(sorted(fits))
    if soc_grid is None:
        soc_grid = np.linspace(0.0, 1.0, 41)
    p = {k: np.empty((len(temps), len(soc_grid))) for k in NAMES}
    du = np.empty((len(temps), len(soc_grid)))
    for j, T in enumerate(temps):
        tf = fits[T]
        L = [f for f in tf.levels if not f.at_bound]
        zs = np.array([f.soc for f in L])
        for k in LEVEL_NAMES:
            p[k][j] = np.exp(np.interp(soc_grid, zs, np.log([f.params[k] for f in L])))
        p["tau1"][j] = tf.tau1
        p["tau2"][j] = tf.tau2
        du[j] = np.interp(soc_grid, zs, [f.du for f in L])
    return ECMTable(temps.astype(float), np.asarray(soc_grid, float), p, du)
