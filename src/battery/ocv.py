"""Open-circuit voltage from the C/20 discharge and charge at 25 degC.

At C/20 (0.145 A) the ohmic and diffusion drops are small but not zero, and the discharge and charge
branches differ by hysteresis plus twice that drop. The OCV is the mean of the two branches where both
exist. The C/20 charge stops at about 88 % SOC, so above that the discharge branch is shifted up by the
half-gap measured just below the end of the charge branch.
"""
from dataclasses import dataclass

import numpy as np

from .data import Record


@dataclass
class OCV:
    soc: np.ndarray   # increasing, 0..1
    v: np.ndarray     # V
    capacity_ah: float

    def __call__(self, z):
        return np.interp(np.clip(z, 0.0, 1.0), self.soc, self.v)

    def dvdz(self, z):
        g = np.gradient(self.v, self.soc)
        return np.interp(np.clip(z, 0.0, 1.0), self.soc, g)


def _branch(rec: Record, sign: int, q: float):
    m = np.sign(np.round(rec.i, 2)) == sign
    idx = np.flatnonzero(m)
    # longest contiguous run of this sign is the C/20 branch
    runs = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
    r = max(runs, key=len)
    t, i, v = rec.t[r], rec.i[r], rec.v[r]
    q_out = np.concatenate([[0.0], np.cumsum(0.5 * (i[1:] + i[:-1]) * np.diff(t))]) / 3600.0
    return t, i, v, q_out


def from_c20(rec: Record, n: int = 201) -> tuple[OCV, dict]:
    _, i_d, v_d, q_d = _branch(rec, +1, 0.0)
    cap = q_d[-1]                                   # Ah delivered at C/20 down to 2.5 V
    z_d = 1.0 - q_d / cap
    _, i_c, v_c, q_c = _branch(rec, -1, 0.0)
    z_c = -q_c / cap                                # q_c is negative on charge; starts at SOC 0
    z = np.linspace(0.0, 1.0, n)
    vd = np.interp(z, z_d[::-1], v_d[::-1])
    vc = np.interp(z, z_c, v_c, right=np.nan)
    top = np.nanmax(z_c)
    gap = 0.5 * (vc - vd)
    ref = (z > top - 0.08) & (z < top - 0.01)
    half_gap_top = float(np.nanmean(gap[ref]))
    ocv = np.where(np.isfinite(vc), 0.5 * (vd + vc), vd + half_gap_top)
    # end points: z = 0 is the 2.5 V cut-off under load; keep the curve monotone
    ocv = np.maximum.accumulate(ocv)
    info = dict(capacity_c20_ah=float(cap), charge_branch_top_soc=float(top),
                mean_half_gap_mV=float(1e3 * np.nanmean(gap)), half_gap_top_mV=1e3 * half_gap_top,
                i_c20_A=float(np.mean(i_d)))
    return OCV(z, ocv, float(cap)), info
