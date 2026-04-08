"""
===============================================================================
Case B: Grid-Scale Battery Arbitrage in Electricity Markets
         Base Version  +  Extension: Throughput-Based Degradation
===============================================================================

Problem Context
---------------
A 2 MWh / 1 MW grid-scale battery participates in the GB day-ahead
electricity market.  The operator buys electricity (charges) when the
day-ahead price is low and sells electricity (discharges) when the price is
high.  This script finds the profit-maximising hourly charge/discharge
schedule over the full data horizon using deterministic linear programming
with perfect price foresight.

Extension: Throughput-Based Degradation
---------------------------------------
The BASE case ignores battery wear.  In reality every kWh of energy cycled
through the battery shortens its useful life, which has a replacement cost.
The DEGRADATION extension adds a simple throughput-based penalty:

    degradation_cost[t] = d · 0.5 · (charge_kw[t] + discharge_kw[t]) · Δt

where d = deg_cost_gbp_per_kwh_throughput (£/kWh of one-way throughput).

The modified objective becomes:
    max  Σ_t [ p[t]·discharge[t]·Δt − p[t]·charge[t]·Δt − degradation_cost[t] ]

This remains fully linear, so no binary variables or nonlinear solver is
needed.  The degradation penalty discourages marginal cycles where the
price spread is too small to cover both efficiency losses AND battery wear.

The script runs TWO scenarios automatically and produces a comparison:
    Scenario 1 (base):        d = 0          (no degradation)
    Scenario 2 (degradation): d = 0.01 £/kWh (configurable)

Mathematical Model
------------------
Sets:
    T = {0, 1, …, N-1}           set of hourly time steps

Decision variables (continuous, per time step t ∈ T):
    charge_kw[t]    ≥ 0          grid → battery charging power     (kW)
    discharge_kw[t] ≥ 0          battery → grid discharging power  (kW)
    soc_kwh[t]                   state of charge at END of hour t  (kWh)

Parameters:
    p[t]       day-ahead price in hour t                           (£/kWh)
    C          battery energy capacity                             (kWh)
    P_ch       maximum charging power                              (kW)
    P_dis      maximum discharging power                           (kW)
    η_ch       charging efficiency                                 (–)
    η_dis      discharging efficiency                              (–)
    SOC_0      state of charge before the first hour               (kWh)
    SOC_end    required state of charge at end of last hour        (kWh)
    Δt         time step duration                                  (h)
    d          degradation cost per kWh of throughput              (£/kWh)

Objective – maximise net profit after degradation:
    max  Σ_{t∈T}  [ p[t] · discharge_kw[t] · Δt          ← revenue
                   − p[t] · charge_kw[t]    · Δt          ← cost
                   − d · 0.5 · (charge[t] + discharge[t]) · Δt ]  ← wear

    When d = 0 this reduces exactly to the base-case objective.

SOC dynamics (energy balance inside the battery):
    soc[t] = soc[t-1]  +  η_ch · charge_kw[t] · Δt
                        −  discharge_kw[t] · Δt / η_dis

    • When charging, only η_ch fraction of the grid energy enters the
      battery (charging losses occur at the AC/DC converter).
    • When discharging, the battery must supply discharge_kw/η_dis
      internally to deliver discharge_kw to the grid (inverter losses).
    • For t = 0 the predecessor soc[t-1] is replaced by the parameter SOC_0.

Constraints:
    (C1)  0  ≤  charge_kw[t]     ≤  P_ch          ∀ t ∈ T
    (C2)  0  ≤  discharge_kw[t]  ≤  P_dis         ∀ t ∈ T
    (C3)  0  ≤  soc_kwh[t]       ≤  C             ∀ t ∈ T
    (C4)  SOC dynamics equality (above)            ∀ t ∈ T
    (C5)  soc_kwh[N-1]           =  SOC_end        (end-of-horizon)

    Note: constraints are IDENTICAL for base and degradation scenarios.
    Only the objective function changes.

Assumptions
-----------
    • Price-taker: battery actions do not affect market prices.
    • Perfect foresight: the full price series is known before optimisation.
    • Degradation is linear in throughput (constant marginal wear cost).
    • No self-discharge, calendar ageing, or ramp limits.
    • No minimum up/down time.

Solver
------
scipy.optimize.linprog with the HiGHS backend (LP).

Input File
----------
Excel (.xlsx/.xls) or CSV with columns:
    timestamp                              datetime
    day_ahead_price_gbp_per_mwh            float, £/MWh  ← used
    imbalance_price_gbp_per_mwh            float         (unused)
    ancillary_availability_gbp_per_mw_per_h float        (unused)
    carbon_intensity_kg_per_kwh_optional    float         (unused)

Output Files  (per scenario, plus comparison)
---------------------------------------------
    results_caseB_{tag}.csv        hourly schedule
    summary_caseB_{tag}.csv        aggregate metrics
    verification_caseB_{tag}.csv   constraint checks
    fig_{tag}_price.png            price time series
    fig_{tag}_charge_discharge.png power schedule
    fig_{tag}_soc.png              SOC trajectory
    comparison_caseB_degradation.csv   side-by-side metrics
    fig_comparison_cumulative.png      cumulative net profit overlay

Limitations
-----------
    • Perfect foresight is unrealistic for real-time trading.
    • Linear degradation model ignores depth-of-discharge effects.
    • No ancillary services, imbalance market, or carbon cost.
    • No bid-offer spread or market impact.
===============================================================================
"""

# ─── Standard library ────────────────────────────────────────────────────────
from pathlib import Path

# ─── Third-party ─────────────────────────────────────────────────────────────
import pandas as pd
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csc_matrix
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates


# ═══════════════════════════════════════════════════════════════════════════════
# Battery parameters (defaults)
# ═══════════════════════════════════════════════════════════════════════════════
DEFAULT_PARAMS: dict = {
    "capacity_kwh":      2000,    # C       – usable energy capacity (kWh)
    "max_charge_kw":     1000,    # P_ch    – rated charge power (kW)
    "max_discharge_kw":  1000,    # P_dis   – rated discharge power (kW)
    "eta_ch":            0.938,   # η_ch    – charging efficiency (0–1)
    "eta_dis":           0.938,   # η_dis   – discharging efficiency (0–1)
    "initial_soc_kwh":   1000,    # SOC_0   – SOC before the first hour (kWh)
    "final_soc_kwh":     1000,    # SOC_end – required SOC after last hour (kWh)
    "dt_hours":          1.0,     # Δt      – time-step duration (h)
    # ── Degradation extension ──
    # d – cost attributed to each kWh of one-way throughput (£/kWh).
    # Set to 0.0 for the base case; a positive value activates the penalty.
    # Typical Li-ion values range from ~0.005 to ~0.03 £/kWh depending on
    # cell chemistry, cycle depth, and replacement cost assumptions.
    "deg_cost_gbp_per_kwh_throughput": 0.01,
}


# ═══════════════════════════════════════════════════════════════════════════════
# 1. load_data  (UNCHANGED from base version)
# ═══════════════════════════════════════════════════════════════════════════════
def load_data(filepath: str) -> pd.DataFrame:
    """
    Load market data, validate columns, and convert price units.

    Unit conversion (explicit):
        price_gbp_per_kwh  =  day_ahead_price_gbp_per_mwh  /  1000

        Example:  100.00 GBP/MWh  =  0.10000 GBP/kWh
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")

    suffix = path.suffix.lower()
    if suffix in (".xlsx", ".xls"):
        df = pd.read_excel(path)
    elif suffix == ".csv":
        df = pd.read_csv(path)
    else:
        raise ValueError(f"Unsupported file type '{suffix}'. "
                         "Use .xlsx, .xls, or .csv.")

    required = ["timestamp", "day_ahead_price_gbp_per_mwh"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"Missing required column(s): {missing}")

    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)

    # ── Unit conversion: GBP/MWh → GBP/kWh  (÷ 1000) ──
    df["price_gbp_per_kwh"] = df["day_ahead_price_gbp_per_mwh"] / 1000.0

    sample_mwh = df["day_ahead_price_gbp_per_mwh"].iloc[0]
    sample_kwh = df["price_gbp_per_kwh"].iloc[0]
    print(f"[load_data] Unit check: {sample_mwh:.2f} GBP/MWh "
          f"= {sample_kwh:.5f} GBP/kWh  (ratio = 1000)")
    print(f"[load_data] Loaded {len(df)} hourly rows  "
          f"({df['timestamp'].iloc[0]}  →  {df['timestamp'].iloc[-1]})")
    print(f"[load_data] Price range: "
          f"{df['price_gbp_per_kwh'].min():.5f} – "
          f"{df['price_gbp_per_kwh'].max():.5f} GBP/kWh")
    return df


# ═══════════════════════════════════════════════════════════════════════════════
# 2. build_and_solve_model  (MODIFIED: degradation penalty in objective)
# ═══════════════════════════════════════════════════════════════════════════════
def build_and_solve_model(df: pd.DataFrame, params: dict) -> dict:
    """
    Formulate and solve the battery arbitrage LP.

    Variable layout  (total length = 3·N):
    ┌────────────────────┬────────────────────────┬────────────────────┐
    │  charge_kw[0..N-1] │  discharge_kw[0..N-1]  │  soc_kwh[0..N-1]  │
    └────────────────────┴────────────────────────┴────────────────────┘
           indices 0…N-1        indices N…2N-1         indices 2N…3N-1

    linprog MINIMISES c·x.  We want to maximise:
        Σ_t [ p[t]·dis[t]·Δt − p[t]·ch[t]·Δt − d·0.5·(ch[t]+dis[t])·Δt ]

    Negating for minimisation, the cost vector coefficients are:
        c_charge[t]    = +p[t]·Δt + 0.5·d·Δt     (buy cost + half-cycle wear)
        c_discharge[t] = −p[t]·Δt + 0.5·d·Δt     (−revenue + half-cycle wear)
        c_soc[t]       = 0

    Sign derivation (step by step for report clarity):
        We maximise  Z = Σ (revenue − cost − degradation)
        linprog minimises, so we minimise  −Z = Σ (cost − revenue + degradation)
        For the charge variable at hour t:
            cost term:        +p[t]·Δt       (buying electricity costs money)
            degradation term: +0.5·d·Δt      (charging contributes to wear)
            → c_charge[t] = p[t]·Δt + 0.5·d·Δt   ← positive = penalises charging
        For the discharge variable at hour t:
            revenue term:     −p[t]·Δt       (selling earns money → negative in min)
            degradation term: +0.5·d·Δt      (discharging also contributes to wear)
            → c_discharge[t] = −p[t]·Δt + 0.5·d·Δt  ← negative when price > 0.5·d

    When d = 0 this reduces exactly to the base-case cost vector.

    Constraints (C1)–(C5) are UNCHANGED from the base version.
    """
    N = len(df)
    price = df["price_gbp_per_kwh"].values

    cap      = params["capacity_kwh"]
    p_ch     = params["max_charge_kw"]
    p_dis    = params["max_discharge_kw"]
    eta_ch   = params["eta_ch"]
    eta_dis  = params["eta_dis"]
    soc_init = params["initial_soc_kwh"]
    soc_end  = params["final_soc_kwh"]
    dt       = params["dt_hours"]
    deg_cost = params["deg_cost_gbp_per_kwh_throughput"]      # d

    # ── Cost vector c  (linprog minimises c·x) ──
    # Degradation adds +0.5·d·Δt to BOTH charge and discharge coefficients.
    # throughput_t = 0.5·(ch[t]+dis[t])·Δt, so each variable's share is 0.5·d·Δt.
    deg_half = 0.5 * deg_cost * dt       # degradation penalty per kW per step

    c = np.concatenate([
        +price * dt + deg_half,   # charge block:    buy cost + degradation
        -price * dt + deg_half,   # discharge block: −revenue + degradation
        np.zeros(N),              # soc block:       no direct cost
    ])

    # ── Variable bounds: (C1), (C2), (C3)  [unchanged] ──
    bounds = (
        [(0.0, p_ch)  for _ in range(N)]      # 0 ≤ charge  ≤ P_ch
        + [(0.0, p_dis) for _ in range(N)]    # 0 ≤ discharge ≤ P_dis
        + [(0.0, cap)   for _ in range(N)]    # 0 ≤ soc ≤ C
    )

    # ── Equality constraints: (C4) SOC dynamics + (C5) final SOC [unchanged] ──
    n_eq  = N + 1           # N dynamics rows + 1 terminal row
    n_var = 3 * N
    rows, cols, vals = [], [], []
    b_eq = np.zeros(n_eq)

    for t in range(N):
        # (C4) SOC dynamics, rearranged for A_eq · x = b_eq:
        #   −η_ch·Δt · charge[t]  +  (Δt/η_dis) · discharge[t]  +  soc[t]  − soc[t-1]  =  {SOC_0 if t=0, else 0}

        # coefficient on charge[t]:   −η_ch · Δt
        rows.append(t);  cols.append(t);            vals.append(-eta_ch * dt)
        # coefficient on discharge[t]: +Δt / η_dis
        rows.append(t);  cols.append(N + t);        vals.append(dt / eta_dis)
        # coefficient on soc[t]:       +1
        rows.append(t);  cols.append(2 * N + t);    vals.append(1.0)

        if t == 0:
            # For t=0, soc[t-1] is the parameter SOC_0, moved to the RHS
            b_eq[0] = soc_init
        else:
            # For t≥1, soc[t-1] is a decision variable on the LHS
            rows.append(t);  cols.append(2 * N + t - 1);  vals.append(-1.0)
            b_eq[t] = 0.0

    # (C5) Terminal constraint: soc[N-1] = SOC_end
    rows.append(N);  cols.append(2 * N + N - 1);  vals.append(1.0)
    b_eq[N] = soc_end

    A_eq = csc_matrix((vals, (rows, cols)), shape=(n_eq, n_var))

    # ── Solve ──
    deg_label = f"d = {deg_cost} £/kWh" if deg_cost > 0 else "no degradation"
    print(f"\n[build_and_solve] LP: {N} hours, {n_var} vars, "
          f"{n_eq} eq. constraints  ({deg_label})")
    result = linprog(c, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")

    if not result.success:
        raise RuntimeError(f"Solver failed: {result.message}")

    x = result.x
    # linprog returns min(c·x).  Our profit = −min(c·x) because c encodes −Z.
    objective = -result.fun

    print(f"[build_and_solve] Solver status  : Optimal")
    print(f"[build_and_solve] Objective value: £{objective:,.2f}")

    # Clean near-zero solver artefacts (avoids −0.0 in output)
    charge_kw    = x[0:N].copy()
    discharge_kw = x[N:2*N].copy()
    soc_kwh      = x[2*N:3*N].copy()
    charge_kw[np.abs(charge_kw) < 1e-8]       = 0.0
    discharge_kw[np.abs(discharge_kw) < 1e-8] = 0.0

    return {
        "charge_kw":        charge_kw,
        "discharge_kw":     discharge_kw,
        "soc_kwh":          soc_kwh,
        "objective_profit": objective,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 3. postprocess_results  (MODIFIED: degradation columns added)
# ═══════════════════════════════════════════════════════════════════════════════
def postprocess_results(df: pd.DataFrame, solution: dict,
                        params: dict) -> tuple:
    """
    Build the hourly results table and compute summary metrics.

    SOC indexing convention
    -----------------------
    soc_kwh[t]       = SOC at the END of hour t  (LP variable)
    soc_begin_kwh[t] = SOC at the START of hour t (= soc_kwh[t-1], or SOC_0)

    This lets readers trace the energy balance row by row:
        soc_begin[t]  →  charge/discharge during hour t  →  soc_kwh[t]

    Profit columns
    --------------
    revenue_gbp              = price × discharge × Δt       (selling)
    cost_gbp                 = price × charge × Δt          (buying)
    gross_profit_gbp         = revenue − cost                (arbitrage P&L)
    degradation_cost_gbp     = d × 0.5 × (charge + discharge) × Δt  (wear)
    net_profit_after_deg_gbp = gross_profit − degradation_cost

    When d = 0 the degradation column is zero and gross = net.

    Returns
    -------
    (results_df, summary_dict)
    """
    dt       = params["dt_hours"]
    soc_init = params["initial_soc_kwh"]
    deg_cost = params["deg_cost_gbp_per_kwh_throughput"]

    # ── Beginning-of-period SOC ──
    # soc_begin[0]  = SOC_0 (the parameter, not the LP variable soc[0])
    # soc_begin[t]  = soc_end[t-1]   for t ≥ 1
    soc_end_arr   = solution["soc_kwh"]
    soc_begin_arr = np.empty_like(soc_end_arr)
    soc_begin_arr[0]  = soc_init
    soc_begin_arr[1:] = soc_end_arr[:-1]

    results = pd.DataFrame({
        "timestamp":         df["timestamp"].values,
        "price_gbp_per_mwh": df["day_ahead_price_gbp_per_mwh"].values,
        "price_gbp_per_kwh": df["price_gbp_per_kwh"].values,
        "charge_kw":         solution["charge_kw"],
        "discharge_kw":      solution["discharge_kw"],
        "soc_begin_kwh":     soc_begin_arr,
        "soc_kwh":           soc_end_arr,       # end-of-period SOC
    })

    # ── Per-hour financials ──
    # Revenue = selling discharge energy to the market at the hourly price
    results["revenue_gbp"] = (
        results["price_gbp_per_kwh"] * results["discharge_kw"] * dt
    )
    # Cost = buying charge energy from the market at the hourly price
    results["cost_gbp"] = (
        results["price_gbp_per_kwh"] * results["charge_kw"] * dt
    )
    # Gross profit = arbitrage P&L before degradation
    results["gross_profit_gbp"] = results["revenue_gbp"] - results["cost_gbp"]

    # ── Degradation cost ──
    # throughput_t = 0.5 × (charge_kw[t] + discharge_kw[t]) × Δt   (kWh)
    # degradation_cost_t = d × throughput_t                         (£)
    results["degradation_cost_gbp"] = (
        deg_cost * 0.5 * (results["charge_kw"] + results["discharge_kw"]) * dt
    )

    # ── Net profit after degradation ──
    # This is the quantity that the LP objective maximises.
    results["net_profit_after_deg_gbp"] = (
        results["gross_profit_gbp"] - results["degradation_cost_gbp"]
    )

    # ── Cumulative net profit (for plotting) ──
    results["cumulative_profit_gbp"] = (
        results["net_profit_after_deg_gbp"].cumsum()
    )

    # ── Summary metrics ──
    total_charge_kwh    = (results["charge_kw"] * dt).sum()
    total_discharge_kwh = (results["discharge_kw"] * dt).sum()
    energy_throughput   = (total_charge_kwh + total_discharge_kwh) / 2.0

    summary = {
        "gross_profit_gbp":           results["gross_profit_gbp"].sum(),
        "total_degradation_cost_gbp": results["degradation_cost_gbp"].sum(),
        "net_profit_after_deg_gbp":   results["net_profit_after_deg_gbp"].sum(),
        "total_charge_kwh":           total_charge_kwh,
        "total_discharge_kwh":        total_discharge_kwh,
        "energy_throughput_kwh":      energy_throughput,
        "equivalent_full_cycles":     energy_throughput / params["capacity_kwh"],
        "initial_soc_kwh":            soc_init,
        "final_soc_kwh":              soc_end_arr[-1],
        "solver_objective_gbp":       solution["objective_profit"],
        "deg_cost_gbp_per_kwh":       deg_cost,
    }

    # ── Cross-check: post-process net profit must match solver objective ──
    obj_diff = abs(summary["net_profit_after_deg_gbp"]
                   - solution["objective_profit"])
    if obj_diff > 0.02:
        print(f"  WARNING: post-process net profit "
              f"(£{summary['net_profit_after_deg_gbp']:.4f}) differs from "
              f"solver objective (£{solution['objective_profit']:.4f}) "
              f"by £{obj_diff:.4f}")

    print("\n══════════════════ RESULTS SUMMARY ══════════════════")
    print(f"  Gross arbitrage profit   : £{summary['gross_profit_gbp']:>12,.2f}")
    print(f"  Total degradation cost   : £{summary['total_degradation_cost_gbp']:>12,.2f}")
    print(f"  Net profit after deg.    : £{summary['net_profit_after_deg_gbp']:>12,.2f}")
    print(f"  Solver objective (check) : £{summary['solver_objective_gbp']:>12,.2f}")
    print(f"  Total energy charged     : {summary['total_charge_kwh']:>12,.1f} kWh")
    print(f"  Total energy discharged  : {summary['total_discharge_kwh']:>12,.1f} kWh")
    print(f"  Energy throughput        : {summary['energy_throughput_kwh']:>12,.1f} kWh")
    print(f"  Equivalent full cycles   : {summary['equivalent_full_cycles']:>12.1f}")
    print(f"  Initial SOC (parameter)  : {summary['initial_soc_kwh']:>12.1f} kWh")
    print(f"  Final SOC   (LP result)  : {summary['final_soc_kwh']:>12.1f} kWh")
    print(f"  Degradation rate         :   {deg_cost} £/kWh throughput")
    print("═════════════════════════════════════════════════════\n")

    return results, summary


# ═══════════════════════════════════════════════════════════════════════════════
# 4. run_verification  (MODIFIED: degradation-aware checks)
# ═══════════════════════════════════════════════════════════════════════════════
def run_verification(results_df: pd.DataFrame, summary: dict,
                     params: dict) -> dict:
    """
    Systematic constraint-satisfaction checks.

    Checks performed:
         1. SOC lower bound       (C3)
         2. SOC upper bound       (C3)
         3. Charge power bound    (C1)
         4. Discharge power bound (C2)
         5. Final SOC target      (C5)
         6. Price unit conversion
         7. Profit consistency:   Σ net_profit_after_deg ≈ solver objective
         8. No simultaneous charge + discharge
         9. SOC dynamics cross-check (recompute from charge/discharge)
        10. Degradation cost ≥ 0
        11. Degradation–throughput crosscheck:
            Σ degradation_cost ≈ d × energy_throughput
    """
    cap      = params["capacity_kwh"]
    p_ch     = params["max_charge_kw"]
    p_dis    = params["max_discharge_kw"]
    eta_ch   = params["eta_ch"]
    eta_dis  = params["eta_dis"]
    soc_init = params["initial_soc_kwh"]
    soc_end  = params["final_soc_kwh"]
    dt       = params["dt_hours"]
    deg_cost = params["deg_cost_gbp_per_kwh_throughput"]
    tol      = 1e-4

    checks = {}

    # ── (1) SOC lower bound ──
    soc_min = results_df["soc_kwh"].min()
    checks["soc_lower_bound"] = {
        "pass": bool(soc_min >= -tol),
        "detail": f"min SOC = {soc_min:.4f} kWh  (limit >= 0)",
    }

    # ── (2) SOC upper bound ──
    soc_max = results_df["soc_kwh"].max()
    checks["soc_upper_bound"] = {
        "pass": bool(soc_max <= cap + tol),
        "detail": f"max SOC = {soc_max:.4f} kWh  (limit <= {cap})",
    }

    # ── (3) Charge power bound ──
    ch_max = results_df["charge_kw"].max()
    checks["charge_power_bound"] = {
        "pass": bool(ch_max <= p_ch + tol),
        "detail": f"max charge = {ch_max:.4f} kW  (limit <= {p_ch})",
    }

    # ── (4) Discharge power bound ──
    dis_max = results_df["discharge_kw"].max()
    checks["discharge_power_bound"] = {
        "pass": bool(dis_max <= p_dis + tol),
        "detail": f"max discharge = {dis_max:.4f} kW  (limit <= {p_dis})",
    }

    # ── (5) Final SOC equals target ──
    final_soc = results_df["soc_kwh"].iloc[-1]
    checks["final_soc_target"] = {
        "pass": bool(abs(final_soc - soc_end) < tol),
        "detail": f"final SOC = {final_soc:.4f} kWh  (target = {soc_end})",
    }

    # ── (6) Price unit conversion ──
    has_col = ("price_gbp_per_kwh" in results_df.columns
               and "price_gbp_per_mwh" in results_df.columns)
    if has_col:
        ratio = (results_df["price_gbp_per_mwh"]
                 / results_df["price_gbp_per_kwh"]).median()
        unit_ok = abs(ratio - 1000.0) < 1.0
    else:
        ratio = float("nan")
        unit_ok = False
    checks["price_unit_conversion"] = {
        "pass": bool(has_col and unit_ok),
        "detail": f"MWh/kWh ratio = {ratio:.1f}  (expected 1000)",
    }

    # ── (7) Profit consistency: Σ net_profit_after_deg ≈ solver objective ──
    # This is the most important check: if the hourly breakdown sums to the
    # same number as the solver's objective, the postprocessing is consistent
    # with the LP formulation.
    post_profit = results_df["net_profit_after_deg_gbp"].sum()
    obj_profit  = summary["solver_objective_gbp"]
    profit_diff = abs(post_profit - obj_profit)
    checks["profit_consistency"] = {
        "pass": bool(profit_diff < 0.02),
        "detail": (f"sum(net_profit_after_deg) = {post_profit:.4f}, "
                   f"solver obj = {obj_profit:.4f}, "
                   f"diff = {profit_diff:.4f}"),
    }

    # ── (8) No simultaneous charging and discharging ──
    # With η_ch · η_dis < 1 the LP should never choose this, but we verify.
    simult = int(((results_df["charge_kw"] > tol)
                  & (results_df["discharge_kw"] > tol)).sum())
    checks["no_simultaneous_ch_dis"] = {
        "pass": simult == 0,
        "detail": f"{simult} hours with simultaneous charge+discharge",
    }

    # ── (9) SOC dynamics cross-check ──
    # Independently recompute SOC from charge/discharge arrays using the
    # same formula as the LP, then compare to the solver's SOC column.
    ch  = results_df["charge_kw"].values
    dis = results_df["discharge_kw"].values
    N   = len(results_df)
    soc_recomputed = np.empty(N)
    for t in range(N):
        prev = soc_init if t == 0 else soc_recomputed[t - 1]
        soc_recomputed[t] = prev + eta_ch * ch[t] * dt - dis[t] * dt / eta_dis
    max_soc_err = float(np.max(np.abs(
        soc_recomputed - results_df["soc_kwh"].values)))
    checks["soc_dynamics_crosscheck"] = {
        "pass": bool(max_soc_err < tol),
        "detail": f"max |recomputed - solver| = {max_soc_err:.6f} kWh",
    }

    # ── (10) Degradation cost non-negative ──
    deg_min = results_df["degradation_cost_gbp"].min()
    checks["degradation_cost_nonneg"] = {
        "pass": bool(deg_min >= -tol),
        "detail": f"min degradation cost = {deg_min:.6f} GBP",
    }

    # ── (11) Degradation–throughput crosscheck ──
    # Verify that: Σ degradation_cost_gbp  =  d × energy_throughput
    # This confirms the throughput definition is used consistently in the
    # objective (LP), the hourly column, and the summary.
    total_deg_from_column = results_df["degradation_cost_gbp"].sum()
    throughput_kwh        = summary["energy_throughput_kwh"]
    expected_deg          = deg_cost * throughput_kwh
    deg_diff              = abs(total_deg_from_column - expected_deg)
    checks["degradation_throughput_crosscheck"] = {
        "pass": bool(deg_diff < 0.01),
        "detail": (f"sum(deg_col) = {total_deg_from_column:.4f}, "
                   f"d * throughput = {expected_deg:.4f}, "
                   f"diff = {deg_diff:.4f}"),
    }

    # ── Print summary ──
    print("══════════════════ VERIFICATION ══════════════════")
    all_pass = True
    for name, res in checks.items():
        tag = "PASS" if res["pass"] else "FAIL"
        if not res["pass"]:
            all_pass = False
        print(f"  [{tag}]  {name:35s}  {res['detail']}")
    print("--------------------------------------------------")
    overall = "ALL CHECKS PASSED" if all_pass else "** SOME CHECKS FAILED **"
    print(f"  Overall: {overall}")
    print("==================================================\n")

    return checks


# ═══════════════════════════════════════════════════════════════════════════════
# 5. plot_results  (MODIFIED: accepts params for true capacity line)
# ═══════════════════════════════════════════════════════════════════════════════
def plot_results(results_df: pd.DataFrame, params: dict,
                 output_dir: str, tag: str = "") -> None:
    """
    Create and save three per-scenario figures.

    Parameters
    ----------
    params : dict
        Battery parameters; used to draw the true capacity line on the SOC
        plot (not the observed max, which may be lower than capacity).
    tag : str
        Prefix for filenames, e.g. "base" → "fig_base_price.png".
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    ts = results_df["timestamp"]
    prefix = f"{tag}_" if tag else ""
    title_suffix = f"  [{tag}]" if tag else ""

    def _fmt(ax, ylabel, title):
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.xaxis.set_major_locator(mdates.AutoDateLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
        ax.tick_params(axis="x", rotation=45)
        ax.grid(True, alpha=0.25, linewidth=0.5)
        ax.legend(loc="best", fontsize=9)

    # (a) Day-ahead price
    fig1, ax1 = plt.subplots(figsize=(13, 3.5))
    ax1.plot(ts, results_df["price_gbp_per_mwh"],
             lw=0.45, color="tab:blue", label="Day-ahead price")
    _fmt(ax1, "Price (£/MWh)", f"Day-Ahead Price{title_suffix}")
    fig1.tight_layout()
    fig1.savefig(out / f"fig_{prefix}price.png", dpi=150)
    plt.close(fig1)

    # (b) Charge / discharge schedule
    fig2, ax2 = plt.subplots(figsize=(13, 3.5))
    ax2.fill_between(ts, results_df["charge_kw"], step="mid",
                     alpha=0.55, color="tab:green", label="Charge (kW)")
    ax2.fill_between(ts, -results_df["discharge_kw"], step="mid",
                     alpha=0.55, color="tab:red", label="Discharge (kW)")
    ax2.axhline(0, color="k", lw=0.4)
    _fmt(ax2, "Power (kW)",
         f"Charge (+) / Discharge (−){title_suffix}")
    fig2.tight_layout()
    fig2.savefig(out / f"fig_{prefix}charge_discharge.png", dpi=150)
    plt.close(fig2)

    # (c) State of charge
    # Use the TRUE capacity from params, not the observed max SOC.
    # This ensures the upper dashed line always shows the physical limit,
    # even if the battery never reaches full capacity in this scenario.
    cap = params["capacity_kwh"]
    fig3, ax3 = plt.subplots(figsize=(13, 3.5))
    ax3.plot(ts, results_df["soc_kwh"],
             lw=0.7, color="tab:purple", label="SOC (kWh)")
    ax3.axhline(0,   color="grey", ls="--", lw=0.4, label="SOC = 0")
    ax3.axhline(cap, color="grey", ls="--", lw=0.4, label=f"Capacity = {cap} kWh")
    ax3.set_ylim(-50, cap * 1.08)
    _fmt(ax3, "SOC (kWh)", f"State of Charge{title_suffix}")
    fig3.tight_layout()
    fig3.savefig(out / f"fig_{prefix}soc.png", dpi=150)
    plt.close(fig3)

    print(f"[plot_results] Saved 3 figures  (prefix='{prefix}')")


# ═══════════════════════════════════════════════════════════════════════════════
# 6. save_outputs  (MODIFIED: tag parameter for per-scenario filenames)
# ═══════════════════════════════════════════════════════════════════════════════
def save_outputs(results_df: pd.DataFrame, summary: dict,
                 verification: dict, output_dir: str,
                 tag: str = "") -> None:
    """Save per-scenario CSV files.  tag is inserted into filenames."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    suffix = f"_{tag}" if tag else ""

    p1 = out / f"results_caseB{suffix}.csv"
    results_df.to_csv(p1, index=False)

    p2 = out / f"summary_caseB{suffix}.csv"
    pd.DataFrame([summary]).to_csv(p2, index=False)

    rows = [{"check": k, "pass": v["pass"], "detail": v["detail"]}
            for k, v in verification.items()]
    p3 = out / f"verification_caseB{suffix}.csv"
    pd.DataFrame(rows).to_csv(p3, index=False)

    print(f"[save_outputs] Saved: {p1.name}, {p2.name}, {p3.name}")


# ═══════════════════════════════════════════════════════════════════════════════
# Comparison plot (overlay cumulative profit for base vs degradation)
# ═══════════════════════════════════════════════════════════════════════════════
def plot_comparison(results_base: pd.DataFrame,
                    results_deg: pd.DataFrame,
                    output_dir: str) -> None:
    """
    Single figure overlaying cumulative net profit for both scenarios.
    The gap between the lines shows how the degradation penalty reduces
    and reshapes the profit trajectory.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(13, 4))
    ts = results_base["timestamp"]

    ax.plot(ts, results_base["cumulative_profit_gbp"],
            lw=0.9, color="tab:blue", label="Base (no degradation)")
    ax.plot(ts, results_deg["cumulative_profit_gbp"],
            lw=0.9, color="tab:orange", label="With degradation")

    ax.set_ylabel("Cumulative Net Profit (£)")
    ax.set_title("Cumulative Profit: Base vs Degradation")
    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.tick_params(axis="x", rotation=45)
    ax.grid(True, alpha=0.25, linewidth=0.5)
    ax.legend(loc="upper left", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "fig_comparison_cumulative.png", dpi=150)
    plt.close(fig)
    print("[plot_comparison] Saved fig_comparison_cumulative.png")


# ═══════════════════════════════════════════════════════════════════════════════
# Scenario runner (avoids repeating the pipeline)
# ═══════════════════════════════════════════════════════════════════════════════
def run_scenario(df: pd.DataFrame, params: dict, output_dir: str,
                 tag: str) -> tuple:
    """
    Run the full optimise → postprocess → verify → plot → save pipeline
    for one scenario.  Returns (results_df, summary_dict).
    """
    solution         = build_and_solve_model(df, params)
    results, summary = postprocess_results(df, solution, params)
    verification     = run_verification(results, summary, params)
    plot_results(results, params, output_dir, tag=tag)
    save_outputs(results, summary, verification, output_dir, tag=tag)
    return results, summary


# ═══════════════════════════════════════════════════════════════════════════════
# 7. main  (runs both scenarios + comparison)
# ═══════════════════════════════════════════════════════════════════════════════
def main() -> None:
    """
    Entry point.  Runs base and degradation scenarios, produces a
    side-by-side comparison CSV and an overlay plot.
    """
    filepath   = "caseB_grid_battery_market_hourly.xlsx"
    output_dir = "."
    params     = DEFAULT_PARAMS.copy()

    deg_rate = params["deg_cost_gbp_per_kwh_throughput"]

    print("=" * 64)
    print("  Case B – Grid-Scale Battery Arbitrage")
    print("  Base  +  Extension: Throughput-Based Degradation")
    print("=" * 64)
    print(f"  Battery       : {params['capacity_kwh']} kWh / "
          f"{params['max_charge_kw']} kW")
    print(f"  Efficiency    : eta_ch={params['eta_ch']}, "
          f"eta_dis={params['eta_dis']}, "
          f"round-trip={params['eta_ch'] * params['eta_dis']:.4f}")
    print(f"  SOC           : init={params['initial_soc_kwh']} kWh, "
          f"final={params['final_soc_kwh']} kWh")
    print(f"  Degradation   : {deg_rate} GBP/kWh throughput")
    print("=" * 64)

    # ── Load data once (shared by both scenarios) ──
    df = load_data(filepath)

    # ── Scenario 1: BASE (no degradation) ──
    print("\n" + "-" * 64)
    print("  SCENARIO 1: BASE CASE  (deg_cost = 0)")
    print("-" * 64)
    params_base = params.copy()
    params_base["deg_cost_gbp_per_kwh_throughput"] = 0.0
    results_base, summary_base = run_scenario(
        df, params_base, output_dir, tag="base")

    # ── Scenario 2: DEGRADATION ──
    print("\n" + "-" * 64)
    print(f"  SCENARIO 2: DEGRADATION  (deg_cost = {deg_rate} GBP/kWh)")
    print("-" * 64)
    params_deg = params.copy()      # uses the default deg_cost > 0
    results_deg, summary_deg = run_scenario(
        df, params_deg, output_dir, tag="degradation")

    # ── Comparison plot ──
    plot_comparison(results_base, results_deg, output_dir)

    # ── Comparison CSV ──
    comparison_keys = [
        "gross_profit_gbp", "total_degradation_cost_gbp",
        "net_profit_after_deg_gbp",
        "total_charge_kwh", "total_discharge_kwh",
        "energy_throughput_kwh", "equivalent_full_cycles",
        "final_soc_kwh",
    ]
    comp_rows = []
    for label, s in [("base", summary_base), ("degradation", summary_deg)]:
        row = {"scenario": label}
        for k in comparison_keys:
            row[k] = s[k]
        comp_rows.append(row)
    comp_df = pd.DataFrame(comp_rows)
    comp_path = Path(output_dir) / "comparison_caseB_degradation.csv"
    comp_df.to_csv(comp_path, index=False)

    # ── Console comparison table ──
    print("\n" + "=" * 64)
    print("  COMPARISON: BASE  vs  DEGRADATION")
    print("=" * 64)
    b = summary_base
    d = summary_deg
    fmt = "  {:<30s}  {:>14s}  {:>14s}  {:>14s}"
    print(fmt.format("Metric", "Base", "Degradation", "Change"))
    print("  " + "-" * 72)

    def _row(label, key, unit="", is_money=False):
        vb, vd = b[key], d[key]
        delta = vd - vb
        if is_money:
            print(fmt.format(label,
                             f"GBP{vb:>10,.2f}", f"GBP{vd:>10,.2f}",
                             f"GBP{delta:>+10,.2f}"))
        else:
            print(fmt.format(label,
                             f"{vb:>10,.1f}{unit}", f"{vd:>10,.1f}{unit}",
                             f"{delta:>+10,.1f}{unit}"))

    _row("Gross profit",           "gross_profit_gbp",           is_money=True)
    _row("Degradation cost",       "total_degradation_cost_gbp", is_money=True)
    _row("Net profit after deg.",  "net_profit_after_deg_gbp",   is_money=True)
    _row("Energy throughput",      "energy_throughput_kwh",       " kWh")
    _row("Equiv. full cycles",     "equivalent_full_cycles")
    _row("Total charge",           "total_charge_kwh",            " kWh")
    _row("Total discharge",        "total_discharge_kwh",         " kWh")
    print("=" * 64)
    print(f"\n  Saved: {comp_path.name}")
    print("\nDone.  Inspect the _base and _degradation files + comparison.\n")


if __name__ == "__main__":
    main()
