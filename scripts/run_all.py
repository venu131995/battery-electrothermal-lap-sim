"""Full pipeline: OCV -> HPPC fits -> thermal identification -> drive-cycle validation -> balances ->
verification -> lap-time stints -> figures and results/summary.json.

    python scripts/run_all.py            (about 6 min on one core)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from battery import data, ecm, fit, lapsim, ocv as O  # noqa: E402
from battery.ecm import Thermal  # noqa: E402

RES = ROOT / "results"; FIG = ROOT / "figures"
RES.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
S = {}
t_start = time.time()


def log(*a):
    print(f"[{time.time() - t_start:6.0f} s]", *a, flush=True)


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


# ---------------------------------------------------------------- 1. OCV
c20 = data.load(data.find("C20 OCV Test_C20_25dC"))
ocv, info = O.from_c20(c20)
S["ocv"] = info
log("OCV", info)

# ---------------------------------------------------------------- 2. HPPC fits
HPPC = {25.0: "25degC_5Pulse_HPPC", 10.0: "10degC_5Pulse_HPPC", 0.0: "0degC_5pulse_HPPC"}
fits = {T: fit.fit_temperature(data.load(data.find(p)), ocv, ocv.capacity_ah, T) for T, p in HPPC.items()}
tab = fit.build_table(fits)
S["hppc"] = {str(T): dict(tau1_s=f.tau1, tau2_s=f.tau2, rmse_mV=f.rmse_mv, pulse_rmse_mV=f.rmse_pulse_mv,
                          pulse_rmse_by_crate_mV=f.pulse_rmse_by_crate_mv, n_levels=len(f.levels),
                          n_levels_used=sum(not l.at_bound for l in f.levels),
                          levels=[dict(soc=l.soc, du_mV=1e3 * l.du, pulse_rmse_mV=l.rmse_pulse_mv, at_bound=l.at_bound,
                                       **{k: float(v) for k, v in l.params.items()}) for l in f.levels])
             for T, f in fits.items()}
mid = lambda T, k: float(np.exp(np.mean(np.log([l.params[k] for l in fits[T].levels if 0.4 <= l.soc <= 0.9]))))
S["hppc_mid_soc_geomean"] = {str(T): {k: mid(T, k) for k in fit.LEVEL_NAMES} for T in fits}
# apparent activation energy of R0 between 0 and 25 degC (mid SOC)
ea = 8.314 * np.log(mid(0.0, "R0") / mid(25.0, "R0")) / (1 / 273.15 - 1 / 298.15)
S["R0_apparent_activation_kJ_per_mol"] = float(ea / 1e3)
log("HPPC", {T: (round(f.tau1, 1), round(f.tau2), round(f.rmse_pulse_mv, 1)) for T, f in fits.items()}, "Ea R0", ea / 1e3)

# ---------------------------------------------------------------- 3. thermal identification (US06, 25 degC)
def heat_from_measurement(d):
    """q = i (U + dU - V_meas) + |i dU|: model-free except for the OCV curve and hysteresis offset."""
    z = 1.0 - np.r_[0, np.cumsum(d.i[:-1] * np.diff(d.t))] / 3600 / ocv.capacity_ah
    du = np.array([tab.offset(zz, tt) for zz, tt in zip(z, d.temp)])
    return d.i * (ocv(z) + du - d.v) + np.abs(d.i * du)


def thermal_run(cth, rth, t, q, tamb, T0):
    n = len(t); T = np.empty(n); T[0] = T0; dt = np.diff(t); tau = cth * rth
    a = np.exp(-dt / tau)
    for k in range(n - 1):
        T[k + 1] = tamb[k] + q[k] * rth + (T[k] - tamb[k] - q[k] * rth) * a[k]
    return T


us06 = data.load(data.find("25degC_US06"))
q_us06 = heat_from_measurement(us06)
sol = least_squares(lambda th: thermal_run(*np.exp(th), us06.t, q_us06, us06.tamb, us06.temp[0]) - us06.temp,
                    np.log([50.0, 3.0]), x_scale="jac")
th = Thermal(*np.exp(sol.x))
S["thermal_fit"] = dict(cth_J_per_K=th.cth, rth_K_per_W=th.rth, tau_min=th.cth * th.rth / 60,
                        fit_case="US06 at 25 degC, heat from measured voltage", rmse_K=rms(sol.fun),
                        q_mean_W=float(np.mean(q_us06)), q_max_W=float(np.max(q_us06)))
log("thermal", S["thermal_fit"])

# ---------------------------------------------------------------- 4. validation (fully predictive)
CASES = [("25degC_Cycle_1", "25 degC"), ("25degC_Cycle_2", "25 degC"), ("25degC_Cycle_3", "25 degC"),
         ("25degC_Cycle_4", "25 degC"), ("25degC_US06", "25 degC (thermal fit)"), ("25degC_HWFTa", "25 degC"),
         ("25degC_UDDS", "25 degC"), ("25degC_LA92", "25 degC"), ("25degC_NN", "25 degC"),
         ("10degC_trise_Cycle_1", "10 degC rising ambient"), ("10degC_trise_Cycle_2", "10 degC rising ambient"),
         ("10degC_trise_Cycle_3", "10 degC rising ambient"), ("10degC_trise_Cycle_4", "10 degC rising ambient")]
val, keep = [], {}
for pat, label in CASES:
    d = data.load(data.find(pat))
    s = ecm.simulate(d.t, d.i, ocv, tab, 1.0, d.temp[0], tamb=d.tamb, thermal=th)
    dt = np.diff(d.t)
    q_int = float(np.sum(s.q[:-1] * dt))
    closure = (th.cth * (s.temp[-1] - s.temp[0]) - (q_int - s.q_conv_int)) / max(q_int, 1e-9)
    ah_int = float(np.sum(d.i[:-1] * dt) / 3600)
    wh_int = float(np.sum((d.i * d.v)[:-1] * dt) / 3600)
    e_ocv = float(np.sum((d.i * s.ocv)[:-1] * dt)); e_term = float(np.sum((d.i * s.v)[:-1] * dt))
    du = s.ocv - ocv(s.z)                       # hysteresis offset used at each step
    e_hys = float(np.sum(np.abs(d.i * du)[:-1] * dt))
    ev = s.v - d.v; et = s.temp - d.temp
    end = d.t > d.t[-1] - 600
    r = dict(case=pat, label=label, duration_min=float(d.t[-1] / 60), ah=-float(d.ah[-1]),
             v_rmse_mV=1e3 * rms(ev), v_bias_mV=1e3 * float(np.mean(ev)), v_mae_mV=1e3 * float(np.mean(np.abs(ev))), v_p99_mV=1e3 * float(np.quantile(np.abs(ev), 0.99)),
             v_rmse_excl_last10min_mV=1e3 * rms(ev[~end]),
             t_rmse_K=rms(et), t_max_meas=float(d.temp.max()), t_max_model=float(s.temp.max()),
             dT_meas=float(d.temp.max() - d.temp[0]), dT_model=float(s.temp.max() - s.temp[0]),
             soc_end_model=float(s.z[-1]),
             charge_balance_rel=abs(ah_int + d.ah[-1]) / abs(d.ah[-1]),
             energy_counter_rel=abs(wh_int + d.wh[-1]) / abs(d.wh[-1]),
             thermal_closure_rel=float(abs(closure)),
             electrical_energy_split=dict(ocv_Wh=e_ocv / 3600, terminal_Wh=e_term / 3600, heat_Wh=q_int / 3600,
                                          hysteresis_Wh=e_hys / 3600,
                                          residual_rel=abs(e_ocv - e_term + e_hys - q_int) / abs(e_ocv)))
    val.append(r)
    if pat in ("25degC_US06", "10degC_trise_Cycle_1", "25degC_NN"):
        keep[pat] = (d, s)
    log(pat, {k: round(v, 3) for k, v in r.items() if isinstance(v, float)})
S["validation"] = val
v25 = [r for r in val if r["case"].startswith("25") and r["case"] != "25degC_US06"]
v10 = [r for r in val if r["case"].startswith("10")]
S["validation_summary"] = dict(
    v_rmse_mV_25C_median=float(np.median([r["v_rmse_mV"] for r in v25])),
    v_rmse_mV_10C_rising_median=float(np.median([r["v_rmse_mV"] for r in v10])),
    v_bias_mV_25C_median=float(np.median([r["v_bias_mV"] for r in v25])),
    v_bias_mV_10C_rising_median=float(np.median([r["v_bias_mV"] for r in v10])),
    dT_ratio_model_over_meas_25C_median=float(np.median([r["dT_model"] / r["dT_meas"] for r in v25])),
    t_rmse_K_25C_median=float(np.median([r["t_rmse_K"] for r in v25])),
    t_rmse_K_10C_rising_median=float(np.median([r["t_rmse_K"] for r in v10])),
    worst_charge_balance_rel=max(r["charge_balance_rel"] for r in val),
    worst_thermal_closure_rel=max(r["thermal_closure_rel"] for r in val),
    worst_energy_split_residual_rel=max(r["electrical_energy_split"]["residual_rel"] for r in val))
log("validation summary", S["validation_summary"])

# ---------------------------------------------------------------- 5. verification: exact ZOH vs adaptive ODE
d = keep["25degC_US06"][0]
m = slice(0, 3000)                     # first 300 s at 0.1 s
t5, i5 = d.t[m], d.i[m]
s_zoh = ecm.simulate(t5, i5, ocv, tab, 1.0, d.temp[0], tamb=d.tamb[m], thermal=th)


def rhs(t, y):
    k = min(np.searchsorted(t5, t, side="right") - 1, len(t5) - 2)
    z, v1, v2, T = y
    p = tab.at(z, T)
    u = ocv(z) + tab.offset(z, T)
    V = u - i5[k] * p["R0"] - ecm.bv_overpotential(i5[k], p["i0"], T) - v1 - v2
    q = i5[k] * (u - V) + abs(i5[k] * tab.offset(z, T))
    return [-i5[k] / 3600 / ocv.capacity_ah, -v1 / p["tau1"] + i5[k] * p["R1"] / p["tau1"],
            -v2 / p["tau2"] + i5[k] * p["R2"] / p["tau2"], (q - (T - d.tamb[m][k]) / th.rth) / th.cth]


ode = solve_ivp(rhs, (t5[0], t5[-1]), [1.0, 0.0, 0.0, d.temp[0]], t_eval=t5, rtol=1e-10, atol=1e-12,
                max_step=0.05, method="LSODA")
S["verification"] = dict(zoh_vs_lsoda_v1_max_abs_uV=1e6 * float(np.max(np.abs(ode.y[1] - s_zoh.v1))),
                         zoh_vs_lsoda_temp_max_abs_mK=1e3 * float(np.max(np.abs(ode.y[3] - s_zoh.temp))),
                         zoh_vs_lsoda_soc_max_abs=float(np.max(np.abs(ode.y[0] - s_zoh.z))))
log("verification", S["verification"])

# ---------------------------------------------------------------- 6. lap-time stints
veh, pack = lapsim.Vehicle(), lapsim.Pack()
runs = {}
for name, kw in [("ideal_battery", dict(ideal=True, th=th)),
                 ("model_air_25C", dict(th=th)),
                 ("model_air_10C", dict(th=th, temp0=10.0, tamb=10.0)),
                 ("model_liquid_25C", dict(th=Thermal(th.cth, th.rth / 4)))]:
    th_r = kw.pop("th")
    runs[name] = lapsim.stint(40, ocv, tab, th_r, veh, pack, **kw)
    L = runs[name]
    log(name, len(L), "laps", "t1", round(L[0]["time_s"], 2), "tlast", round(L[-1]["time_s"], 2),
        "Tmax", round(max(x["temp_max"] for x in L), 1), "zend", round(L[-1]["z_end"], 3))
ideal = runs["ideal_battery"]
S["lapsim"] = dict(
    vehicle=veh.__dict__, pack=dict(pack.__dict__, n_cells=pack.n_cells,
                                    nominal_kwh=pack.n_cells * ocv.capacity_ah * 3.6 / 1e3),
    track_km=float(len(lapsim.synthetic_track()[1]) * lapsim.synthetic_track()[0] / 1e3),
    runs={k: v for k, v in runs.items()},
    summary={k: dict(n_laps=len(v), first_lap_s=v[0]["time_s"], last_lap_s=v[-1]["time_s"],
                     total_time_s=float(sum(x["time_s"] for x in v)),
                     time_lost_vs_ideal_s=float(sum(x["time_s"] for x in v[:len(ideal)]) - sum(x["time_s"] for x in ideal[:len(v)])),
                     race_15_laps_s=float(sum(x["time_s"] for x in v[:15])) if len(v) >= 15 else None,
                     laps_before_first_power_cut=next((x["lap"] - 1 for x in v if x["p_avail_kw"] < 0.99 * veh.p_motor / 1e3), len(v)),
                     t_cell_max=float(max(x["temp_max"] for x in v)), v_cell_min=float(min(x["v_cell_min"] for x in v)),
                     energy_kwh=float(sum(x["e_batt_kwh"] for x in v)),
                     energy_not_deliverable_frac=float(sum(x["shortfall_frac"] * x["e_batt_kwh"] for x in v) / sum(x["e_batt_kwh"] for x in v)))
             for k, v in runs.items()})

# power capability map
zz = np.linspace(0.1, 1.0, 37); TT = np.linspace(0.0, 25.0, 26)
cap = np.array([[lapsim.cell_power_capability(lapsim.CellState(z, T), ocv, tab, pack) for z in zz] for T in TT])
S["power_capability_W_per_cell"] = dict(at_25C_90pct=float(cap[-1, np.argmin(abs(zz - 0.9))]),
                                        at_25C_20pct=float(cap[-1, np.argmin(abs(zz - 0.2))]),
                                        at_0C_90pct=float(cap[0, np.argmin(abs(zz - 0.9))]),
                                        at_0C_20pct=float(cap[0, np.argmin(abs(zz - 0.2))]))
log("capability", S["power_capability_W_per_cell"])

# ---------------------------------------------------------------- 7. figures
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"font.size": 10, "axes.linewidth": 1.2, "xtick.direction": "in", "ytick.direction": "in",
                     "xtick.top": True, "ytick.right": True, "legend.frameon": True, "legend.edgecolor": "k"})

# OCV
_, _, vd, qd = O._branch(c20, +1, 0); _, _, vc, qc = O._branch(c20, -1, 0)
fig, ax = plt.subplots(figsize=(5.2, 3.6))
ax.plot(1 - qd / ocv.capacity_ah, vd, lw=1, label="C/20 discharge")
ax.plot(-qc / ocv.capacity_ah, vc, lw=1, label="C/20 charge")
ax.plot(ocv.soc, ocv.v, "k", lw=1.6, label="OCV (mean of branches)")
ax.set_xlabel("SOC (-)"); ax.set_ylabel("Voltage (V)"); ax.legend(loc="lower right"); fig.tight_layout()
fig.savefig(FIG / "ocv.png", dpi=180); plt.close(fig)

# HPPC parameters vs SOC
fig, axs = plt.subplots(2, 2, figsize=(8, 5.6))
for (T, f), c in zip(sorted(fits.items()), ["tab:blue", "tab:green", "tab:red"]):
    z = [l.soc for l in f.levels]
    for ax, k, sc, lab in zip(axs.ravel(), ["R0", "i0", "R1", "R2"], [1e3, 1, 1e3, 1e3],
                              ["R0 (mOhm)", "i0 (A)", f"R1 (mOhm)", "R2 (mOhm)"]):
        ax.semilogy(z, [l.params[k] * sc for l in f.levels], "o-", color=c, ms=3, label=f"{T:.0f} degC")
        ax.set_ylabel(lab); ax.set_xlabel("SOC (-)")
axs[0, 0].legend(loc="upper right")
fig.tight_layout(); fig.savefig(FIG / "hppc_parameters.png", dpi=180); plt.close(fig)

# HPPC fit example: 25 degC, mid SOC
rec = data.load(data.find(HPPC[0.0]))
lv = fit.split_levels(rec)
ix = lv[len(lv) // 2]
f0 = min(fits[0.0].levels, key=lambda l: abs(l.soc - (1 + rec.ah[ix][0] / ocv.capacity_ah)))
fig, ax = plt.subplots(figsize=(6.4, 3.4))
tt = rec.t[ix] - rec.t[ix][0]
p = dict(f0.params, tau1=fits[0.0].tau1, tau2=fits[0.0].tau2)
a1, a2 = np.exp(-1.0 / p["tau1"]), np.exp(-1.0 / p["tau2"])
zz_ = 1 + rec.ah[ix] / ocv.capacity_ah
vm = (ocv(zz_) + f0.du - rec.i[ix] * p["R0"] - ecm.bv_overpotential(rec.i[ix], p["i0"], rec.temp[ix])
      - fit._rc(rec.i[ix], a1, p["R1"]) - fit._rc(rec.i[ix], a2, p["R2"]))
ax.plot(tt / 60, rec.v[ix], "k", lw=1, label="measured")
ax.plot(tt / 60, vm, "r--", lw=1, label="model")
ax.set_xlabel("time (min)"); ax.set_ylabel("Voltage (V)"); ax.set_title(f"HPPC at 0 degC, SOC {f0.soc:.2f}")
ax.legend(loc="lower right"); fig.tight_layout(); fig.savefig(FIG / "hppc_fit_0C.png", dpi=180); plt.close(fig)

# drive cycles
for pat, fn in [("25degC_US06", "drive_us06_25C.png"), ("10degC_trise_Cycle_1", "drive_trise10_cycle1.png"),
                ("25degC_NN", "drive_nn_25C.png")]:
    d, s = keep[pat]
    fig, axs = plt.subplots(3, 1, figsize=(7.2, 6.4), sharex=True)
    axs[0].plot(d.t / 60, d.i, lw=0.4, color="0.4"); axs[0].set_ylabel("Current (A)")
    axs[1].plot(d.t / 60, d.v, "k", lw=0.5, label="measured"); axs[1].plot(d.t / 60, s.v, "r", lw=0.5, alpha=0.8, label="model")
    axs[1].set_ylabel("Voltage (V)"); axs[1].legend(loc="lower left")
    axs[2].plot(d.t / 60, d.temp, "k", lw=1, label="measured case"); axs[2].plot(d.t / 60, s.temp, "r", lw=1, label="model")
    axs[2].plot(d.t / 60, d.tamb, color="tab:blue", lw=1, ls=":", label="chamber")
    axs[2].set_ylabel("Temperature (degC)"); axs[2].set_xlabel("time (min)"); axs[2].legend(loc="upper left")
    r = next(x for x in val if x["case"] == pat)
    axs[0].set_title(f"{pat}: V RMSE {r['v_rmse_mV']:.0f} mV, T RMSE {r['t_rmse_K']:.2f} K")
    fig.tight_layout(); fig.savefig(FIG / fn, dpi=180); plt.close(fig)

# capability map (rainbow)
fig, ax = plt.subplots(figsize=(5.6, 3.8))
cs = ax.contourf(zz, TT, cap, levels=20, cmap="jet")
fig.colorbar(cs, ax=ax, label="10 s power capability per cell (W)")
ax.set_xlabel("SOC (-)"); ax.set_ylabel("Cell temperature (degC)")
fig.tight_layout(); fig.savefig(FIG / "power_capability_map.png", dpi=180); plt.close(fig)

# stint
fig, axs = plt.subplots(3, 1, figsize=(6.4, 6.6), sharex=True)
for name, c in [("ideal_battery", "k"), ("model_air_25C", "tab:red"), ("model_liquid_25C", "tab:blue"),
                ("model_air_10C", "tab:green")]:
    L = runs[name]; n = [x["lap"] for x in L]
    axs[0].plot(n, [x["time_s"] for x in L], "o-", ms=3, color=c, label=name.replace("_", " "))
    axs[1].plot(n, [x["temp_max"] for x in L], "o-", ms=3, color=c)
    axs[2].plot(n, [x["z_end"] for x in L], "o-", ms=3, color=c)
axs[0].set_ylabel("Lap time (s)"); axs[1].set_ylabel("Max cell T (degC)"); axs[2].set_ylabel("SOC at lap end")
axs[2].set_xlabel("Lap"); axs[0].legend(loc="upper left", fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "stint.png", dpi=180); plt.close(fig)

S["runtime_s"] = time.time() - t_start
(RES / "summary.json").write_text(json.dumps(S, indent=1, default=float))
log("done")
