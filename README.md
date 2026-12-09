# Li-ion Cell Electro-Thermal Model, Validated on Drive Cycles and Coupled to a Lap-Time Simulation

How well can a compact, physics-based cell model predict voltage and temperature of a real Li-ion cell
under aggressive, varying load, and what does that model change when it sits inside a lap-time simulation?

Data: Panasonic 18650PF (2.9 Ah NCA cell), tested by P. Kollmeyer at the University of Wisconsin-Madison
(Mendeley Data, [doi:10.17632/wykht8y7tg.1](https://doi.org/10.17632/wykht8y7tg.1), CC BY 4.0): C/20 OCV test,
five-pulse HPPC tests at 0, 10 and 25 degC, nine drive cycles at 25 degC and four drive cycles with a rising
ambient temperature (10 to 23 degC), all logged at 0.1-1 s with the cell case temperature.

## In short

| Question | Answer |
|---|---|
| How accurate is the voltage on cycles **not used in fitting**? | **23 mV** median RMSE over 8 drive cycles at 25 degC (13-38 mV; p99 error 52-166 mV, largest near the 2.5 V cut-off). |
| ...and the cell temperature (fully predictive: only current and chamber air temperature go in)? | **0.37 K** median RMSE at 25 degC; 0.64 K with a rising ambient. |
| Do the balances close? | Charge: Coulomb count vs tester counter within 0.14 %. Electrical energy = terminal energy + heat + hysteresis loss to 2e-16. Thermal energy closes to 4e-14. |
| Is the time integration right? | The exact zero-order-hold update agrees with an independent adaptive ODE solver (LSODA, rtol 1e-10) to **2.4 uV** and **0.33 mK**. |
| What does the battery model change in a lap-time simulation? | Over a 15-lap stint the cell limits cost **27 s** against an ideal battery (1047 s vs 1020 s). In the ideal-battery run, **24 %** of the energy the laps ask for could not actually be delivered above 2.5 V. |
| What limits the pace? | Voltage sag, not heat. Power is cut from lap 4, when the cells first hit their 6C or 2.5 V limit within a lap, and at low SOC the voltage floor dominates. Air cooling adds a thermal derate on laps 12-14; liquid cooling keeps the cells at **37 degC instead of 59 degC** but saves only **3.4 s** over 15 laps. |
| What does the model get wrong? | It under-predicts the temperature rise by about **23 %** (median), most on gentle cycles, most likely because reversible (entropic) heat is not modelled. On the rising-ambient tests, run at the end of the campaign, the voltage is **54 mV too high** on average: the cell had aged (the dataset reports 1C capacity falling from 2.8 to 2.3 Ah over the tests), and the model uses fresh-cell parameters. |

## Model

**Electrical.** Second-order equivalent circuit with a charge-transfer term:

    V = OCV(z) + dU(z,T) - i R0(z,T) - (2RT/F) asinh(i / 2 i0(z,T)) - v1 - v2
    dv_k/dt = (i R_k - v_k) / tau_k,   dz/dt = -i / (3600 Q)

* **OCV** is the mean of the C/20 discharge and charge branches (Q = 2.995 Ah at C/20). The charge branch stops at
  87 % SOC; above that the discharge branch is shifted by the half-gap measured just below.
* **dU** is the hysteresis offset of the discharge branch, fitted per SOC level (-40 to -118 mV, the same size as the
  measured C/20 half-gap of 53-77 mV, as it should be).
* **Butler-Volmer term.** A linear R0 alone left large pulse errors at 0 degC because the drop is not linear in
  current. The five pulse currents (0.5-6C) at each SOC level separate the ohmic and the charge-transfer parts.
  The double-layer time constant is far below the 1 s logging step, so the term is instantaneous.
* **Two relaxation times** per temperature, shared by all SOC levels: 10.8 s and 435 s at 25 degC, 6.1 s and
  420 s at 0 degC. Fitted per level they were not identifiable at 1 s logging (tau1 sat on its bound, tau2 wandered
  from 25 to 700 s).
* **Temperature.** Tables at 0, 10 and 25 degC, interpolated linearly in 1/T (log of each parameter).
  R0 at mid SOC: 24, 33 and 43 mOhm; apparent activation energy 15 kJ/mol. i0 falls 8-fold from 25 to 0 degC.

**Thermal.** One lumped node: Cth dT/dt = q - (T - Tamb)/Rth, with the irreversible heat
q = i (OCV - V) (ohmic, charge transfer, polarisation and hysteresis loss). Cth = 88 J/K and Rth = 6.1 K/W
(time constant 8.9 min) were fitted on the US06 cycle, using heat computed from the **measured** voltage, so the
thermal fit does not inherit the electrical model's errors.

**Numerics.** Current and ambient temperature are held constant over each logged step, and every state update is
the exact solution of its linear ODE over that step. Identification: all SOC levels of one temperature are fitted
together (5 values per level + 2 shared time constants, about 70 unknowns, 75-100k voltage samples) with
`scipy.optimize.least_squares`, using the block-sparse Jacobian structure to group finite differences.

**Lap-time simulation** (illustrative vehicle and track, not a real car or venue): 900 kg, 200 kW at the wheels,
120 kW regen, CdA 1.1, mu 1.7, 90 % drivetrain efficiency, on a synthetic 2.4 km circuit; pack 96s40p of these
cells (3840 cells, 41 kWh), cell limits 6C discharge (the highest tested rate), 3C charge, 2.5 V, and a linear
power derate from 55 to 65 degC. Quasi-steady-state speed profile (cornering limit, forward pass with power and
friction circle, backward braking pass). The battery state at the start of each lap sets the power ceiling; the
lap's power trace then drives the cell model (Newton solve of P = i V(i) at each step). If the cells cannot deliver
the lap without hitting 2.5 V or 6C, the ceiling is lowered by 4 % and the lap is re-run.

## Results

Voltage and temperature on the held-out cycles (fit: HPPC tests and the C/20 test; thermal fit: US06):

| Cycle | V RMSE (mV) | V bias (mV) | T RMSE (K) | measured / model temperature rise (K) |
|---|---|---|---|---|
| 25 degC Cycle 1 | 24.4 | +10.4 | 0.46 | 8.2 / 7.0 |
| 25 degC Cycle 2 | 25.3 | +7.4 | 0.37 | 4.0 / 3.0 |
| 25 degC Cycle 3 | 18.4 | +8.4 | 0.33 | 4.0 / 3.4 |
| 25 degC Cycle 4 | 37.6 | +15.5 | 0.40 | 3.6 / 2.9 |
| 25 degC HWFET | 34.9 | +18.5 | 0.46 | 4.2 / 2.1 |
| 25 degC UDDS | 12.9 | +2.1 | 0.37 | 1.5 / 0.7 |
| 25 degC LA92 | 18.4 | +8.4 | 0.24 | 2.3 / 1.6 |
| 25 degC NN | 22.0 | +10.0 | 0.30 | 4.2 / 3.3 |
| 25 degC US06 (thermal fit) | 32.0 | +15.5 | 0.50 | 7.4 / 6.1 |
| 10 degC rising ambient, Cycles 1-4 | 57-70 | +46 to +56 | 0.61-0.65 | 13.9-17.0 / 13.4-15.5 |

![held-out NN cycle at 25 degC](figures/drive_nn_25C.png)

HPPC fit quality (pulse samples only): 13.3 mV at 25 degC, 16.6 mV at 10 degC, 23.6 mV at 0 degC, roughly equal
at all C-rates (8-16 mV at 25 degC from 0.5C to 6C), so the Butler-Volmer term captures the current dependence.
The lowest-SOC levels at 0 and 10 degC, where R0 ran onto its bound (deep discharge, not identifiable), are left
out of the tables.

![HPPC fit at 0 degC](figures/hppc_fit_0C.png)

| Stint, 15 laps | Time | Max cell temperature |
|---|---|---|
| Ideal battery (no cell limits; not deliverable) | 1020.5 s | 64.5 degC |
| Cell model, air cooled, 25 degC | 1047.1 s | 58.8 degC (derate active) |
| Cell model, liquid cooled (Rth / 4), 25 degC | 1043.7 s | 37.3 degC |
| Cell model, air cooled, cold start at 10 degC | 1046.1 s | 48.3 degC |

A warmer cell has lower resistance and so more power: the cold start loses 0.4 s on lap 1 and the liquid-cooled
pack is slightly slower than the air-cooled one in the final, voltage-limited laps.

![stint](figures/stint.png)

Other figures: `figures/ocv.png`, `hppc_parameters.png`, `drive_us06_25C.png`, `drive_trise10_cycle1.png`,
`power_capability_map.png` (10 s power vs SOC and temperature).
All numbers: `results/summary.json`.

## Verification and balances

| Check | Result |
|---|---|
| RC step response vs analytic solution | 1e-12 V |
| Capacitor energy: i v_k = v_k^2/R_k + d(C v_k^2/2), exact step integrals | closes to 1e-9 (relative) |
| Thermal energy: Cth dT = integral of q - integral of (T - Tamb)/Rth | 4e-14 (relative), every cycle |
| Electrical energy: OCV energy = terminal energy + heat - hysteresis loss | 2e-16 (relative), every cycle |
| Charge: integral of i dt vs the tester's Ah counter | within 0.14 % (data consistency) |
| Exact ZOH integrator vs LSODA (300 s of US06, rtol 1e-10) | 2.4 uV (RC state), 0.33 mK, 3e-11 in SOC |
| Parameter recovery: synthetic HPPC with known parameters and 0.5 mV noise | tau within 5 %, R0 within 3 %, R2 within 5 %, dU within 2 mV |
| Lap simulation: periodic lap, net wheel work = drag + rolling losses | 1e-9 (relative) |
| Power-driven cell solve delivers the requested power | 1e-7 W |

`pytest tests` runs all of these (10 tests).

## Limitations

* **Entropic heat** is not modelled, so heating is under-predicted by about a quarter. Measuring dU/dT (for example
  from OCV at several temperatures) is the next step.
* **Ageing**: fresh-cell parameters. The rising-ambient tests at the end of the campaign show a +54 mV bias.
* **Hysteresis** is a fixed discharge-branch offset; a dynamic hysteresis state would be needed for charge-heavy use.
* **One lumped thermal node** for the case temperature; no core-to-surface gradient, which matters above a few C.
* Validated up to **6-7C** pulses (the test range). A racing cell runs at far higher C-rates; the method carries
  over, the parameters do not.
* The vehicle, track and pack are **illustrative**; the lap-time numbers show the coupling, not a real car.

## Run

    pip install -r requirements.txt
    python scripts/download_data.py      # 56 MB subset into data/raw
    python scripts/run_all.py            # about 7 min on one core
    pytest tests

If `download_data.py` stops with "download failed" or "Mendeley returned a web page", the site is blocking scripted downloads.
Download these folders by hand from the [dataset page](https://doi.org/10.17632/wykht8y7tg.1) and put their
.mat files under `data/raw/`, replacing spaces by underscores: `25degC/5 pulse disch`,
`25degC/C20 OCV and 1C discharge tests_start_of_tests`, `25degC/Drive cycles`, `10degC/5 pulse test`,
`0degC/5 pulse` and `10degC Trise` (e.g. `data/raw/25degC/Drive_cycles/*.mat`).
