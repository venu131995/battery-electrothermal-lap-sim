import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from battery import ecm, fit, lapsim  # noqa: E402
from battery.data import Record  # noqa: E402
from battery.ecm import ECMTable, Thermal  # noqa: E402
from battery.ocv import OCV  # noqa: E402

LIN_OCV = OCV(np.linspace(0, 1, 101), 3.0 + 1.2 * np.linspace(0, 1, 101), 3.0)
P = dict(R0=0.03, i0=4.0, R1=0.004, tau1=8.0, R2=0.02, tau2=400.0)


def const_table(p=P, du=-0.05):
    soc = np.array([0.0, 1.0])
    return ECMTable(np.array([25.0]), soc, {k: np.full((1, 2), v) for k, v in p.items()}, np.full((1, 2), du))


def test_rc_step_matches_analytic():
    t = np.arange(0, 600.0, 0.5); i = np.where(t < 300, 3.0, 0.0)
    s = ecm.simulate(t, i, LIN_OCV, const_table(), 0.9, 25.0)
    v1 = np.where(t <= 300, 3 * P["R1"] * (1 - np.exp(-t / P["tau1"])),
                  3 * P["R1"] * (1 - np.exp(-300 / P["tau1"])) * np.exp(-(t - 300) / P["tau1"]))
    assert np.max(np.abs(s.v1 - v1)) < 1e-12
    z_end = 0.9 - 3.0 * 300 / 3600 / 3.0
    assert abs(s.z[-1] - z_end) < 1e-12


def test_capacitor_energy_balance_exact():
    rng = np.random.default_rng(0)
    t = np.cumsum(rng.uniform(0.05, 0.2, 4000)); i = rng.normal(2, 4, 4000)
    s = ecm.simulate(t, i, LIN_OCV, const_table(), 0.8, 25.0)
    for j in (1, 2):
        e_in, e_diss, e_store = s.e_cap_loss[j]
        assert abs(e_in - e_diss - e_store) < 1e-9 * max(abs(e_in), 1.0)


def test_thermal_closure_exact():
    rng = np.random.default_rng(1)
    t = np.cumsum(rng.uniform(0.05, 0.2, 5000)); i = rng.normal(3, 5, 5000)
    tamb = 20 + 5 * np.sin(t / 200)
    th = Thermal(45.0, 3.5)
    s = ecm.simulate(t, i, LIN_OCV, const_table(), 0.9, 22.0, tamb=tamb, thermal=th)
    q_int = np.sum(s.q[:-1] * np.diff(t))
    assert abs(th.cth * (s.temp[-1] - s.temp[0]) - (q_int - s.q_conv_int)) < 1e-9 * q_int


def test_heat_is_dissipation():
    t = np.arange(0, 100.0, 0.1); i = np.full_like(t, 5.0)
    s = ecm.simulate(t, i, LIN_OCV, const_table(), 0.9, 25.0)
    expected = i * (i * P["R0"] + ecm.bv_overpotential(i, P["i0"], 25.0) + s.v1 + s.v2) + np.abs(i * 0.05)
    assert np.allclose(s.q, expected, rtol=0, atol=1e-12)
    assert np.all(s.q >= 0)


def test_bv_small_current_limit_is_linear():
    i0 = 3.0; Rct = 8.314462618 * 298.15 / 96485.33212 / i0
    assert abs(ecm.bv_overpotential(1e-4, i0, 25.0) / 1e-4 - Rct) < 1e-6 * Rct


def _synthetic_hppc(params_by_level, tau1, tau2, noise=0.5e-3, seed=0):
    """Three SOC levels, five pulses each (0.5..6C), 1 s logging, 20 min rests, SOC steps in log gaps."""
    rng = np.random.default_rng(seed)
    T, V, I, AH = [], [], [], []
    t0, ah = 0.0, 0.0
    for z_start, p in params_by_level:
        ah = -(1 - z_start) * 3.0
        ts = np.arange(0, 5 * 1210 + 1, 1.0)
        i = np.zeros_like(ts)
        for n, c in enumerate([0.5, 1, 2, 4, 6]):
            i[(ts >= n * 1210 + 1) & (ts < n * 1210 + 11)] = c * 3.0
        ahs = ah - np.r_[0, np.cumsum(i[:-1])] / 3600
        z = 1 + ahs / 3.0
        a1, a2 = np.exp(-1 / tau1), np.exp(-1 / tau2)
        v = (LIN_OCV(z) + p["du"] - i * p["R0"] - ecm.bv_overpotential(i, p["i0"], 25.0)
             - fit._rc(i, a1, p["R1"]) - fit._rc(i, a2, p["R2"]))
        T.append(ts + t0); V.append(v + rng.normal(0, noise, len(v))); I.append(i); AH.append(ahs)
        t0 = T[-1][-1] + 3000.0                       # log gap with the SOC step
    cat = np.concatenate
    n = sum(len(x) for x in T)
    return Record("synthetic", cat(T), cat(V), cat(I), cat(AH), np.zeros(n), np.full(n, 25.0), np.full(n, 25.0))


def test_fit_recovers_synthetic_parameters():
    truth = [(0.8, dict(R0=0.025, i0=3.0, R1=0.004, R2=0.02, du=-0.07)),
             (0.5, dict(R0=0.028, i0=5.0, R1=0.005, R2=0.015, du=-0.06)),
             (0.3, dict(R0=0.032, i0=2.0, R1=0.008, R2=0.03, du=-0.05))]
    rec = _synthetic_hppc(truth, 6.0, 300.0)
    tf = fit.fit_temperature(rec, LIN_OCV, 3.0, 25.0)
    assert len(tf.levels) == 3
    assert abs(tf.tau1 / 6.0 - 1) < 0.05 and abs(tf.tau2 / 300.0 - 1) < 0.05
    for lv, (_, p) in zip(sorted(tf.levels, key=lambda l: -l.soc), truth):
        assert abs(lv.params["R0"] / p["R0"] - 1) < 0.03
        assert abs(lv.params["R2"] / p["R2"] - 1) < 0.05
        assert abs(lv.du - p["du"]) < 2e-3
    assert tf.rmse_mv < 0.6


def test_power_capability_respects_cutoff():
    tab = const_table(); pack = lapsim.Pack()
    for z in (0.1, 0.5, 0.9):
        st = lapsim.CellState(z, 25.0)
        p = lapsim.cell_power_capability(st, LIN_OCV, tab, pack)
        e = LIN_OCV(z) + tab.offset(z, 25.0)
        # find the current that gives p and check the voltage
        i = np.linspace(0, pack.i_dis_max, 200001)
        V = e - i * P["R0"] - ecm.bv_overpotential(i, P["i0"], 25.0)
        k = np.argmin(np.abs(i * V - p))
        assert V[k] >= pack.v_min - 1e-3 and i[k] <= pack.i_dis_max + 1e-9


def test_lap_energy_balance():
    veh = lapsim.Vehicle(); ds, kappa = lapsim.synthetic_track()
    v, dt, pw = lapsim.speed_profile(ds, kappa, veh, 150e3)
    vm = 0.5 * (v + np.roll(v, -1))
    drag = (0.5 * veh.rho * veh.cda * vm ** 2 + veh.crr * veh.mass * 9.81) * vm
    # periodic lap: net wheel work = resistive losses (kinetic energy returns to its start value)
    assert abs(np.sum(pw * dt) - np.sum(drag * dt)) < 1e-9 * np.sum(drag * dt)
    assert np.all(v <= np.minimum(np.sqrt(veh.mu * 9.81 / np.maximum(kappa, 1e-9)), veh.v_max) + 1e-9)


def test_run_power_delivers_requested_power():
    tab = const_table(); pack = lapsim.Pack(); th = Thermal(45.0, 3.5)
    st = lapsim.CellState(0.8, 25.0)
    p = np.r_[np.full(50, 30.0), np.full(50, -10.0)]
    out = lapsim.run_power(st, np.full(100, 0.2), p, LIN_OCV, tab, th, 25.0, pack, 3.0)
    assert out["clipped"] == 0
    assert np.allclose(out["i"] * out["v"], p, atol=1e-7)


@pytest.mark.skipif(not (ROOT / "data" / "raw").exists(), reason="dataset not downloaded")
def test_dataset_counters_consistent():
    from battery import data
    d = data.load(data.find("25degC_US06"))
    ah = np.sum(d.i[:-1] * np.diff(d.t)) / 3600
    assert abs(ah + d.ah[-1]) / abs(d.ah[-1]) < 5e-3
