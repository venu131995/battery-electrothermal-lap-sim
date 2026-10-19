"""Second-order equivalent circuit (R0 + two RC pairs) coupled to a lumped thermal node.

    V   = OCV(z) + dU(z) - i R0 - eta_ct(i) - v1 - v2
          dU: discharge-branch hysteresis offset from the HPPC fit
          eta_ct = (2 R T / F) asinh(i / (2 i0)): symmetric Butler-Volmer charge-transfer overpotential,
          treated as instantaneous (the double-layer time constant is far below the 0.1-1 s logging step)
    dvk/dt = -vk / tau_k + i Rk / tau_k          (k = 1, 2)
    dz/dt  = -i / (3600 Q)
    Cth dT/dt = q - (T - Tamb) / Rth
    q = i (OCV + dU - V) + |i| |dU|      irreversible heat: ohmic, charge transfer, polarisation, and the
                                          hysteresis loss (on discharge q = i (OCV - V), OCV = mean of branches);
                                          reversible (entropic) heat is neglected

Current and ambient temperature are held constant over each logged step (zero-order hold), so every
update below is the exact solution of the linear ODE over that step, not a Runge-Kutta approximation.
Parameters are tables over SOC at each test temperature; between temperatures log(R) and log(tau) are
interpolated linearly in 1/T (Arrhenius-like), and held constant outside the tested range.
"""
from dataclasses import dataclass, field

import numpy as np

from .ocv import OCV

KELVIN = 273.15
NAMES = ("R0", "i0", "R1", "tau1", "R2", "tau2")
F_CONST = 96485.33212
R_GAS = 8.314462618


def bv_overpotential(i, i0, temp_c):
    """Symmetric Butler-Volmer (alpha = 0.5) overpotential for current i (A) and exchange current i0 (A)."""
    return 2.0 * R_GAS * (np.asarray(temp_c) + KELVIN) / F_CONST * np.arcsinh(np.asarray(i) / (2.0 * i0))


@dataclass
class ECMTable:
    temps_c: np.ndarray                 # (nT,) increasing
    soc: np.ndarray                     # (nz,) increasing
    p: dict = field(default_factory=dict)   # name -> (nT, nz)
    du: np.ndarray | None = None        # (nT, nz) OCV offset of the discharge branch, V

    def offset(self, z, temp_c):
        """Discharge-branch OCV offset (hysteresis), linear in SOC and in 1/T."""
        if self.du is None:
            return 0.0
        z = np.clip(z, self.soc[0], self.soc[-1])
        rows = np.array([np.interp(z, self.soc, self.du[j]) for j in range(len(self.temps_c))])
        if len(self.temps_c) == 1:
            return float(rows[0])
        x = 1.0 / (np.clip(temp_c, self.temps_c[0], self.temps_c[-1]) + KELVIN)
        xs = 1.0 / (self.temps_c + KELVIN)
        return float(np.interp(x, xs[::-1], rows[::-1]))

    def at(self, z, temp_c):
        """Parameters at scalar or array z and temperature (degC)."""
        z = np.clip(z, self.soc[0], self.soc[-1])
        x = 1.0 / (np.clip(temp_c, self.temps_c[0], self.temps_c[-1]) + KELVIN)
        xs = 1.0 / (self.temps_c + KELVIN)            # decreasing with T
        out = {}
        for k in NAMES:
            rows = np.array([np.interp(z, self.soc, np.log(self.p[k][j])) for j in range(len(self.temps_c))])
            if len(self.temps_c) == 1:
                out[k] = np.exp(rows[0])
                continue
            # interpolate along 1/T (xs decreasing -> flip)
            if np.ndim(z) == 0 and np.ndim(x) == 0:
                out[k] = float(np.exp(np.interp(x, xs[::-1], rows[::-1])))
            else:
                zz, xx = np.broadcast_arrays(z, x)
                rows = np.array([np.interp(zz.ravel(), self.soc, np.log(self.p[k][j])) for j in range(len(self.temps_c))])
                res = np.empty(zz.size)
                for n in range(zz.size):
                    res[n] = np.interp(xx.ravel()[n], xs[::-1], rows[::-1, n])
                out[k] = np.exp(res).reshape(zz.shape)
        return out


@dataclass
class Thermal:
    cth: float   # J/K
    rth: float   # K/W  (cell case to chamber air)


@dataclass
class SimResult:
    t: np.ndarray
    v: np.ndarray
    z: np.ndarray
    temp: np.ndarray
    q: np.ndarray        # irreversible heat, W
    v1: np.ndarray
    v2: np.ndarray
    ocv: np.ndarray
    q_conv_int: float    # J, exact integral of (T - Tamb)/Rth
    e_cap_loss: dict     # per RC pair: (int i*vk dt, int vk^2/Rk dt, stored energy change)


def simulate(t, i, ocv: OCV, table: ECMTable, z0: float, temp0: float, tamb=None,
             thermal: Thermal | None = None, temp_meas=None, capacity_ah: float | None = None) -> SimResult:
    """Run the model on a measured current trace.

    thermal given  -> temperature is a model state (fully predictive, uses tamb)
    thermal None   -> temperature taken from temp_meas (or held at temp0)
    """
    n = len(t)
    q_ah = capacity_ah or ocv.capacity_ah
    dt = np.diff(t)
    tamb = np.full(n, temp0) if tamb is None else np.asarray(tamb, float)
    z = np.empty(n); v1 = np.zeros(n); v2 = np.zeros(n); T = np.empty(n)
    V = np.empty(n); Q = np.empty(n); U = np.empty(n)
    z[0] = z0; T[0] = temp0
    q_conv = 0.0
    caps = {1: [0.0, 0.0, 0.0], 2: [0.0, 0.0, 0.0]}
    for k in range(n):
        Tk = T[k] if thermal is not None else (temp_meas[k] if temp_meas is not None else temp0)
        T[k] = Tk
        p = table.at(z[k], Tk)
        U[k] = ocv(z[k]) + table.offset(z[k], Tk)
        V[k] = U[k] - i[k] * p["R0"] - bv_overpotential(i[k], p["i0"], Tk) - v1[k] - v2[k]
        Q[k] = i[k] * (U[k] - V[k]) + abs(i[k] * table.offset(z[k], Tk))
        if k == n - 1:
            break
        h = dt[k]
        z[k + 1] = z[k] - i[k] * h / (3600.0 * q_ah)
        for j, (vv, R, tau) in enumerate(((v1, p["R1"], p["tau1"]), (v2, p["R2"], p["tau2"])), start=1):
            a = np.exp(-h / tau)
            x0, xinf = vv[k], i[k] * R
            vv[k + 1] = xinf + (x0 - xinf) * a
            # exact integrals over the step for the capacitor energy check
            int_v = xinf * h + (x0 - xinf) * tau * (1 - a)
            int_v2 = xinf ** 2 * h + 2 * xinf * (x0 - xinf) * tau * (1 - a) + (x0 - xinf) ** 2 * tau / 2 * (1 - a * a)
            caps[j][0] += i[k] * int_v
            caps[j][1] += int_v2 / R
            caps[j][2] += 0.5 * (tau / R) * (vv[k + 1] ** 2 - x0 ** 2)
        if thermal is not None:
            tau_th = thermal.cth * thermal.rth
            a = np.exp(-h / tau_th)
            d0 = T[k] - tamb[k]; dinf = Q[k] * thermal.rth
            T[k + 1] = tamb[k] + dinf + (d0 - dinf) * a
            q_conv += (dinf * h + (d0 - dinf) * tau_th * (1 - a)) / thermal.rth
    return SimResult(np.asarray(t), V, z, T, Q, v1, v2, U, q_conv, caps)
