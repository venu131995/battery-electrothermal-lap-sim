"""Quasi-steady-state lap-time simulation with the cell model in the loop.

Vehicle and track are ILLUSTRATIVE (round numbers for a light single-seater on a synthetic 2.6 km circuit,
not any real car or venue). The point is the coupling: the battery state (SOC, temperature, polarisation)
sets the power the car can use, and the lap's power trace drives the battery model.

Per lap:
  1. available battery power = min(motor limit, n_cells * cell power capability at the lap-start state)
  2. classic QSS speed profile: cornering limit sqrt(mu g R), forward pass (power + grip), backward pass (braking)
  3. wheel power along the lap -> battery power (drive efficiency, regen cap) -> per-cell power trace
  4. cell model driven by power: at each step solve P = i * V(i) for the current, update states exactly
  5. if the cells cannot deliver that lap (2.5 V floor or 6C limit), lower the power ceiling and re-run it
The 'ideal' reference skips the limits in step 1 and 5 (it still records how far the cells were overdriven).
"""
from dataclasses import dataclass, field

import numpy as np

from .ecm import ECMTable, Thermal, bv_overpotential
from .ocv import OCV

G = 9.81


@dataclass
class Vehicle:
    mass: float = 900.0          # kg incl. driver
    cda: float = 1.1             # m2
    rho: float = 1.2             # kg/m3
    crr: float = 0.012
    mu: float = 1.7              # tyre friction (lat and long, friction circle)
    p_motor: float = 200e3       # W at the wheels
    eta: float = 0.90            # battery -> wheel and wheel -> battery
    p_regen: float = 120e3       # W into the battery
    v_max: float = 75.0          # m/s


@dataclass
class Pack:
    n_series: int = 96
    n_parallel: int = 40
    v_min: float = 2.5           # cell cut-off, V
    i_dis_max: float = 17.4      # A per cell (6C, the highest rate in the test data)
    i_chg_max: float = 8.7       # A per cell (3C)
    t_derate: tuple = (55.0, 65.0)   # degC: linear power derate from 100 % to 0 % (illustrative policy)

    @property
    def n_cells(self):
        return self.n_series * self.n_parallel


def synthetic_track(ds: float = 2.0):
    """2.6 km circuit: (length m, radius m; inf = straight). Closes on itself only in length, not geometry."""
    segs = [(450, np.inf), (60, 25), (180, np.inf), (90, 60), (250, np.inf), (70, 20), (120, np.inf),
            (150, 120), (300, np.inf), (55, 18), (160, np.inf), (110, 45), (220, np.inf), (85, 30), (100, np.inf)]
    kappa = np.concatenate([np.full(int(L / ds), 0.0 if np.isinf(R) else 1.0 / R) for L, R in segs])
    return ds, kappa


def speed_profile(ds, kappa, veh: Vehicle, p_wheel_max: float):
    n = len(kappa)
    v_lim = np.minimum(np.sqrt(veh.mu * G / np.maximum(kappa, 1e-9)), veh.v_max)
    drag = lambda v: 0.5 * veh.rho * veh.cda * v ** 2 + veh.crr * veh.mass * G

    def a_long_avail(v, k):
        ay = v ** 2 * kappa[k]
        return veh.mu * G * np.sqrt(max(0.0, 1.0 - (ay / (veh.mu * G)) ** 2))

    # lap is periodic: start the forward pass from the slowest point
    k0 = int(np.argmin(v_lim))
    order = np.r_[np.arange(k0, n), np.arange(0, k0)]
    vf = np.empty(n); vf[order[0]] = v_lim[order[0]]
    for a, b in zip(order[:-1], order[1:]):
        v = vf[a]
        f_trac = min(p_wheel_max / max(v, 1.0), veh.mass * a_long_avail(v, a))
        acc = (f_trac - drag(v)) / veh.mass
        vf[b] = min(np.sqrt(max(v * v + 2 * acc * ds, 0.0)), v_lim[b])
    vb = np.empty(n); vb[order[-1]] = vf[order[-1]]
    for a, b in zip(order[::-1][:-1], order[::-1][1:]):
        v = vb[a]
        dec = a_long_avail(v, a) + drag(v) / veh.mass
        vb[b] = min(np.sqrt(v * v + 2 * dec * ds), vf[b])
    v = np.minimum(vf, vb)
    vn = np.roll(v, -1)
    dt = 2 * ds / (v + vn)
    acc = (vn - v) / dt
    p_wheel = (veh.mass * acc + drag(0.5 * (v + vn))) * 0.5 * (v + vn)
    return v, dt, p_wheel


def wheel_to_battery(p_wheel, veh: Vehicle):
    return np.where(p_wheel > 0, p_wheel / veh.eta, np.maximum(p_wheel * veh.eta, -veh.p_regen))


@dataclass
class CellState:
    z: float
    temp: float
    v1: float = 0.0
    v2: float = 0.0


def cell_power_capability(st: CellState, ocv: OCV, tab: ECMTable, pack: Pack) -> float:
    """Discharge power (W per cell) available now: largest i <= i_dis_max with V(i) >= v_min, times V."""
    p = tab.at(st.z, st.temp)
    e = ocv(st.z) + tab.offset(st.z, st.temp) - st.v1 - st.v2
    V = lambda i: e - i * p["R0"] - bv_overpotential(i, p["i0"], st.temp)
    if V(pack.i_dis_max) >= pack.v_min:
        i = pack.i_dis_max
    elif V(0.0) <= pack.v_min:
        return 0.0
    else:
        lo, hi = 0.0, pack.i_dis_max
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if V(mid) >= pack.v_min else (lo, mid)
        i = lo
    lo_t, hi_t = pack.t_derate
    derate = np.clip((hi_t - st.temp) / (hi_t - lo_t), 0.0, 1.0)
    return float(derate * i * V(i))


def run_power(st: CellState, t_step, p_cell, ocv: OCV, tab: ECMTable, th: Thermal, tamb: float,
              pack: Pack, capacity_ah: float):
    """Drive one cell with a power trace (W, discharge positive). Exact ZOH updates, Newton for i."""
    n = len(p_cell)
    out = dict(i=np.empty(n), v=np.empty(n), z=np.empty(n), temp=np.empty(n), q=np.empty(n), clipped=0,
               shortfall_J=0.0)
    for k in range(n):
        p = tab.at(st.z, st.temp)
        u = ocv(st.z) + tab.offset(st.z, st.temp)
        e = u - st.v1 - st.v2
        P = p_cell[k]
        i = P / max(e, 1e-3)
        for _ in range(30):                      # Newton on f(i) = i V(i) - P
            bv = bv_overpotential(i, p["i0"], st.temp)
            Vi = e - i * p["R0"] - bv
            dbv = 2 * 8.314462618 * (st.temp + 273.15) / 96485.33212 / np.sqrt((2 * p["i0"]) ** 2 + i * i)
            f = i * Vi - P
            df = Vi - i * (p["R0"] + dbv)
            if abs(df) < 1e-9:
                break
            step = f / df
            i -= step
            if abs(step) < 1e-9:
                break
        i_lim = np.clip(i, -pack.i_chg_max, pack.i_dis_max)
        Vt = lambda ii: e - ii * p["R0"] - bv_overpotential(ii, p["i0"], st.temp)
        if i_lim > 0 and Vt(i_lim) < pack.v_min:     # voltage floor: largest current that keeps V >= v_min
            lo, hi = 0.0, i_lim
            for _ in range(50):
                mid = 0.5 * (lo + hi)
                lo, hi = (mid, hi) if Vt(mid) >= pack.v_min else (lo, mid)
            i_lim = lo
        if i_lim != i:
            out["clipped"] += 1
            out["shortfall_J"] += (P - i_lim * Vt(i_lim)) * t_step[k]
        i = i_lim
        V = Vt(i)
        q = i * (u - V) + abs(i * tab.offset(st.z, st.temp))
        h = t_step[k]
        out["i"][k], out["v"][k], out["z"][k], out["temp"][k], out["q"][k] = i, V, st.z, st.temp, q
        st.z -= i * h / (3600.0 * capacity_ah)
        a1, a2 = np.exp(-h / p["tau1"]), np.exp(-h / p["tau2"])
        st.v1 = i * p["R1"] + (st.v1 - i * p["R1"]) * a1
        st.v2 = i * p["R2"] + (st.v2 - i * p["R2"]) * a2
        tau_th = th.cth * th.rth
        st.temp = tamb + q * th.rth + (st.temp - tamb - q * th.rth) * np.exp(-h / tau_th)
    return out


def stint(n_laps, ocv: OCV, tab: ECMTable, th: Thermal, veh: Vehicle, pack: Pack, z0=1.0, temp0=25.0,
          tamb=25.0, capacity_ah=None, ideal=False):
    """Run consecutive laps. ideal=True: battery never limits power (reference for the lap-time cost)."""
    capacity_ah = capacity_ah or ocv.capacity_ah
    ds, kappa = synthetic_track()
    st = CellState(z0, temp0)
    laps = []
    for lap in range(n_laps):
        if ideal:
            p_avail = veh.p_motor
        else:
            p_cap = cell_power_capability(st, ocv, tab, pack) * pack.n_cells
            p_avail = min(veh.p_motor, p_cap * veh.eta)
        if p_avail < 0.05 * veh.p_motor:
            break
        # the capability above is for the lap-start state; if the cells would still hit the voltage floor
        # or current limit during the lap, cut the power ceiling by 4 % and re-run the lap from the same start
        start = CellState(st.z, st.temp, st.v1, st.v2)
        for attempt in range(25):
            v, dt, pw = speed_profile(ds, kappa, veh, p_avail)
            pb = wheel_to_battery(pw, veh)
            st = CellState(start.z, start.temp, start.v1, start.v2)
            tr = run_power(st, dt, pb / pack.n_cells, ocv, tab, th, tamb, pack, capacity_ah)
            e_lap = np.sum(np.maximum(pb, 0) * dt) / pack.n_cells
            if ideal or tr["shortfall_J"] <= 1e-3 * e_lap:
                break
            p_avail *= 0.96
        laps.append(dict(lap=lap + 1, time_s=float(dt.sum()), p_avail_kw=p_avail / 1e3,
                         v_max_kmh=float(3.6 * v.max()), e_batt_kwh=float(np.sum(pb * dt) / 3.6e6),
                         z_end=float(st.z), temp_max=float(tr["temp"].max()), v_cell_min=float(tr["v"].min()),
                         i_cell_max=float(tr["i"].max()), clipped=int(tr["clipped"]),
                         shortfall_frac=float(tr["shortfall_J"] / max(np.sum(np.maximum(pb, 0) * dt) / pack.n_cells, 1e-9)),
                         lap_reruns=attempt))
        if st.z < 0.05:
            break
    return laps
