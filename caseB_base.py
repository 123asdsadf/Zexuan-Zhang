"""
===============================================================================
Case B (Base Version): Grid-Scale Battery Arbitrage in Electricity Markets
===============================================================================

Problem Context
---------------
A 2 MWh / 1 MW grid-scale battery participates in the GB day-ahead
electricity market.  The operator buys electricity (charges) when the
day-ahead price is low and sells electricity (discharges) when the price is
high.  This script finds the profit-maximising hourly charge/discharge
schedule over the full data horizon using deterministic linear programming
with perfect price foresight.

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

Objective – maximise total arbitrage profit:
    max  Σ_{t∈T}  [ p[t] · discharge_kw[t] · Δt
                   − p[t] · charge_kw[t]    · Δt ]

    Charging = buying from market  → cost.
    Discharging = selling to market → revenue.

SOC dynamics (energy balance inside the battery):
    soc[t] = soc[t-1]  +  η_ch · charge_kw[t] · Δt
                        −  discharge_kw[t] · Δt / η_dis

    • When charging, only η_ch fraction of the grid energy enters the
      battery (charging losses).
    • When discharging, the battery must supply discharge_kw/η_dis
      internally to deliver discharge_kw to the grid (discharging losses).
    • For t = 0 the predecessor soc[t-1] is replaced by the parameter SOC_0.

Constraints:
    (C1)  0  ≤  charge_kw[t]     ≤  P_ch          ∀ t ∈ T
    (C2)  0  ≤  discharge_kw[t]  ≤  P_dis         ∀ t ∈ T
    (C3)  0  ≤  soc_kwh[t]       ≤  C             ∀ t ∈ T
    (C4)  SOC dynamics equality (above)            ∀ t ∈ T
    (C5)  soc_kwh[N-1]           =  SOC_end        (end-of-horizon)

Note: simultaneous charging and discharging is not explicitly forbidden.
However, with round-trip efficiency η_ch · η_dis < 1 the LP will never
choose it because it destroys value.  We verify this in post-processing.

Assumptions
-----------
    • Price-taker: battery actions do not affect market prices.
    • Perfect foresight: the full price series is known before optimisation.
    • No degradation, self-discharge, calendar ageing, or ramp limits.
    • No minimum up/down time.

Solver
------
scipy.optimize.linprog with the HiGHS backend (LP).  To port to PuLP:
install PuLP (`pip install pulp`) and replace build_and_solve_model() —
the mathematical formulation is identical.

Input File
----------
Excel (.xlsx/.xls) or CSV with columns:
    timestamp                              datetime
    day_ahead_price_gbp_per_mwh            float, £/MWh  ← used
    imbalance_price_gbp_per_mwh            float         (unused in base)
    ancillary_availability_gbp_per_mw_per_h float        (unused in base)
    carbon_intensity_kg_per_kwh_optional    float         (unused in base)

Output Files
------------
    results_caseB.csv        hourly schedule with all required columns
    summary_caseB.csv        key aggregate metrics
    verification_caseB.csv   constraint-satisfaction evidence
    fig_price.png            day-ahead price time series
    fig_charge_discharge.png charge/discharge power schedule
    fig_soc.png              state-of-charge trajectory

Limitations
-----------
    • Perfect foresight is unrealistic for real-time trading.
    • No degradation or cycle-life cost.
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
matplotlib.use("Agg")                 # non-interactive backend for scripting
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
}


# ═══════════════════════════════════════════════════════════════════════════════
# 1. load_data
# ═══════════════════════════════════════════════════════════════════════════════
def load_data(filepath: str) -> pd.DataFrame:
    """
    Load market data, validate columns, and convert price units.

    Unit conversion (explicit):
        price_gbp_per_kwh  =  day_ahead_price_gbp_per_mwh  /  1000

        Example:  100.00 GBP/MWh  =  0.10000 GBP/kWh

    This ensures all energy quantities (kW, kWh) and the price share the
    same unit base throughout the optimisation and results.

    Parameters
    ----------
    filepath : str or path-like
        Path to .xlsx, .xls, or .csv data file.

    Returns
    -------
    pd.DataFrame
        Cleaned DataFrame with columns including price_gbp_per_kwh.
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")

    # ── Read depending on file extension ──
    suffix = path.suffix.lower()
    if suffix in (".xlsx", ".xls"):
        df = pd.read_excel(path)
    elif suffix == ".csv":
        df = pd.read_csv(path)
    else:
        raise ValueError(f"Unsupported file type '{suffix}'. Use .xlsx, .xls, or .csv.")

    # ── Check required columns ──
    required = ["timestamp", "day_ahead_price_gbp_per_mwh"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"Missing required column(s): {missing}")

    # ── Parse and sort ──
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)

    # ── Unit conversion: GBP/MWh → GBP/kWh ──
    # 1 MWh = 1000 kWh, so  £/MWh ÷ 1000 = £/kWh
    df["price_gbp_per_kwh"] = df["day_ahead_price_gbp_per_mwh"] / 1000.0

    # ── Print unit-conversion sanity check ──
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
# 2. build_and_solve_model
# ═══════════════════════════════════════════════════════════════════════════════
def build_and_solve_model(df: pd.DataFrame, params: dict) -> dict:
    """
    Formulate and solve the battery arbitrage LP.

    Variable layout  (total length = 3·N):
    ┌────────────────────┬────────────────────────┬────────────────────┐
    │  charge_kw[0..N-1] │  discharge_kw[0..N-1]  │  soc_kwh[0..N-1]  │
    └────────────────────┴────────────────────────┴────────────────────┘
           indices 0…N-1        indices N…2N-1         indices 2N…3N-1

    Because linprog MINIMISES, we minimise the negative of profit:
        min  Σ_t [ +p[t]·charge[t]·Δt  −  p[t]·discharge[t]·Δt ]
                   ~~~~ cost ~~~~         ~~~~~ revenue ~~~~~

    Equality constraints  (N + 1 rows):
        Rows 0…N-1:  SOC dynamics  (one per time step)
        Row N:        end-of-horizon soc[N-1] = SOC_end

    SOC dynamics rearranged for A_eq · x = b_eq form:
        −η_ch·Δt · charge[t]  +  (Δt/η_dis) · discharge[t]  +  soc[t]  −  soc[t-1]  =  0
        (for t = 0, the −soc[t-1] term is absent and b_eq[0] = SOC_0)

    Returns
    -------
    dict with keys: charge_kw, discharge_kw, soc_kwh, objective_profit
    """
    N = len(df)
    price = df["price_gbp_per_kwh"].values          # £/kWh

    # ── Unpack parameters ──
    cap      = params["capacity_kwh"]                # C
    p_ch     = params["max_charge_kw"]               # P_ch
    p_dis    = params["max_discharge_kw"]             # P_dis
    eta_ch   = params["eta_ch"]                       # η_ch
    eta_dis  = params["eta_dis"]                      # η_dis
    soc_init = params["initial_soc_kwh"]              # SOC_0
    soc_end  = params["final_soc_kwh"]                # SOC_end
    dt       = params["dt_hours"]                     # Δt

    # ── Cost vector c  (linprog minimises c·x) ──
    c = np.concatenate([
        +price * dt,       # charge block:    buying cost (positive = bad)
        -price * dt,       # discharge block: selling revenue (negative = good)
        np.zeros(N),       # soc block:       no direct cost
    ])

    # ── Variable bounds: (C1), (C2), (C3) ──
    bounds = (
        [(0.0, p_ch)  for _ in range(N)]      # 0 ≤ charge  ≤ P_ch
        + [(0.0, p_dis) for _ in range(N)]    # 0 ≤ discharge ≤ P_dis
        + [(0.0, cap)   for _ in range(N)]    # 0 ≤ soc ≤ C
    )

    # ── Equality constraints: (C4) SOC dynamics + (C5) final SOC ──
    # Sparse triplet construction for A_eq
    n_eq  = N + 1           # N dynamics rows + 1 terminal row
    n_var = 3 * N
    rows, cols, vals = [], [], []
    b_eq = np.zeros(n_eq)

    for t in range(N):
        # coefficient on charge[t]:   −η_ch · Δt
        rows.append(t);  cols.append(t);            vals.append(-eta_ch * dt)

        # coefficient on discharge[t]: +Δt / η_dis
        rows.append(t);  cols.append(N + t);        vals.append(dt / eta_dis)

        # coefficient on soc[t]:       +1
        rows.append(t);  cols.append(2 * N + t);    vals.append(1.0)

        if t == 0:
            # soc[0] = SOC_0 + η_ch·charge[0]·Δt − discharge[0]·Δt/η_dis
            # Rearranged: −η_ch·Δt·ch[0] + Δt/η_dis·dis[0] + soc[0] = SOC_0
            b_eq[0] = soc_init
        else:
            # soc[t] − soc[t-1] = η_ch·Δt·ch[t] − Δt/η_dis·dis[t]
            # Rearranged: ... + soc[t] − soc[t-1] = 0
            # coefficient on soc[t-1]:  −1
            rows.append(t);  cols.append(2 * N + t - 1);  vals.append(-1.0)
            b_eq[t] = 0.0

    # (C5) Terminal constraint:  soc[N-1] = SOC_end
    rows.append(N);  cols.append(2 * N + N - 1);  vals.append(1.0)
    b_eq[N] = soc_end

    A_eq = csc_matrix((vals, (rows, cols)), shape=(n_eq, n_var))

    # ── Solve ──
    print(f"\n[build_and_solve] LP size: {N} hours, "
          f"{n_var} variables, {n_eq} equality constraints")
    result = linprog(c, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")

    if not result.success:
        raise RuntimeError(f"Solver did not find an optimal solution: "
                           f"{result.message}")

    x = result.x
    profit = -result.fun        # negate because we minimised −profit

    print(f"[build_and_solve] Solver status : Optimal")
    print(f"[build_and_solve] Total profit  : £{profit:,.2f}")

    # ── Clean near-zero values to avoid -0.0 artefacts ──
    charge_kw    = x[0:N]
    discharge_kw = x[N:2*N]
    soc_kwh      = x[2*N:3*N]
    charge_kw[np.abs(charge_kw) < 1e-8]       = 0.0
    discharge_kw[np.abs(discharge_kw) < 1e-8] = 0.0

    return {
        "charge_kw":        charge_kw,
        "discharge_kw":     discharge_kw,
        "soc_kwh":          soc_kwh,
        "objective_profit":  profit,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 3. postprocess_results
# ═══════════════════════════════════════════════════════════════════════════════
def postprocess_results(df: pd.DataFrame, solution: dict,
                        params: dict) -> tuple:
    """
    Build the hourly results table and compute summary metrics.

    SOC indexing convention
    -----------------------
    The LP variable soc_kwh[t] is the SOC at the END of hour t (i.e. after
    charging/discharging in that hour).  For reporting clarity we also
    include soc_begin_kwh[t], which is the SOC at the START of hour t
    (= soc_kwh[t-1], or initial_soc_kwh for t = 0).  This lets readers
    trace the energy balance row-by-row:

        soc_begin[t]  →  charge/discharge during hour t  →  soc_end[t]

    Profit convention (consistent with the LP objective)
    ----------------------------------------------------
        revenue[t]  = price[t] × discharge_kw[t] × Δt     (selling)
        cost[t]     = price[t] × charge_kw[t]    × Δt     (buying)
        net_profit[t] = revenue[t] − cost[t]

    Returns
    -------
    (results_df, summary_dict)
    """
    dt       = params["dt_hours"]
    soc_init = params["initial_soc_kwh"]

    # ── Construct the beginning-of-period SOC column ──
    # soc_begin[0] = SOC_0 (the parameter, not the LP variable)
    # soc_begin[t] = soc_end[t-1]  for t ≥ 1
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

    # ── Per-hour financials (must match the LP objective exactly) ──
    # Revenue = selling energy to the market
    results["revenue_gbp"] = (
        results["price_gbp_per_kwh"] * results["discharge_kw"] * dt
    )
    # Cost = buying energy from the market
    results["cost_gbp"] = (
        results["price_gbp_per_kwh"] * results["charge_kw"] * dt
    )
    # Net profit per hour
    results["net_profit_gbp"] = results["revenue_gbp"] - results["cost_gbp"]

    # ── Cumulative profit (useful for plotting and report discussion) ──
    results["cumulative_profit_gbp"] = results["net_profit_gbp"].cumsum()

    # ── Summary metrics ──
    total_profit       = results["net_profit_gbp"].sum()
    total_charge_kwh   = (results["charge_kw"] * dt).sum()
    total_discharge_kwh = (results["discharge_kw"] * dt).sum()
    energy_throughput  = (total_charge_kwh + total_discharge_kwh) / 2.0

    summary = {
        "total_profit_gbp":       total_profit,
        "total_charge_kwh":       total_charge_kwh,
        "total_discharge_kwh":    total_discharge_kwh,
        "energy_throughput_kwh":  energy_throughput,
        "equivalent_full_cycles": energy_throughput / params["capacity_kwh"],
        "initial_soc_kwh":        soc_init,                     # ← from params
        "final_soc_kwh":          soc_end_arr[-1],              # ← from LP
        "solver_objective_gbp":   solution["objective_profit"],
    }

    # ── Cross-check: postprocess profit must match solver objective ──
    obj_diff = abs(total_profit - solution["objective_profit"])
    if obj_diff > 0.01:
        print(f"  ⚠ WARNING: post-process profit (£{total_profit:.4f}) differs "
              f"from solver objective (£{solution['objective_profit']:.4f}) "
              f"by £{obj_diff:.4f}")

    print("\n══════════════════ RESULTS SUMMARY ══════════════════")
    print(f"  Total profit             : £{summary['total_profit_gbp']:>12,.2f}")
    print(f"  Solver objective (check) : £{summary['solver_objective_gbp']:>12,.2f}")
    print(f"  Total energy charged     : {summary['total_charge_kwh']:>12,.1f} kWh")
    print(f"  Total energy discharged  : {summary['total_discharge_kwh']:>12,.1f} kWh")
    print(f"  Energy throughput        : {summary['energy_throughput_kwh']:>12,.1f} kWh")
    print(f"  Equivalent full cycles   : {summary['equivalent_full_cycles']:>12.1f}")
    print(f"  Initial SOC (parameter)  : {summary['initial_soc_kwh']:>12.1f} kWh")
    print(f"  Final SOC   (LP result)  : {summary['final_soc_kwh']:>12.1f} kWh")
    print("═════════════════════════════════════════════════════\n")

    return results, summary


# ═══════════════════════════════════════════════════════════════════════════════
# 4. run_verification
# ═══════════════════════════════════════════════════════════════════════════════
def run_verification(results_df: pd.DataFrame, summary: dict,
                     params: dict) -> dict:
    """
    Systematic constraint-satisfaction checks.  Each check returns PASS/FAIL
    with a numeric detail.  The results can be saved to CSV as coursework
    evidence.

    Checks performed:
        1. SOC lower bound       (C3):  soc ≥ 0
        2. SOC upper bound       (C3):  soc ≤ C
        3. Charge power bound    (C1):  charge ≤ P_ch
        4. Discharge power bound (C2):  discharge ≤ P_dis
        5. Final SOC target      (C5):  soc[N-1] = SOC_end
        6. Price unit conversion:       GBP/kWh column present and correct
        7. Profit consistency:          Σ net_profit  ≈  solver objective
        8. No simultaneous charge/discharge
        9. SOC dynamics cross-check:    recompute SOC from charge/discharge
                                        and compare to solver's SOC column
    """
    cap      = params["capacity_kwh"]
    p_ch     = params["max_charge_kw"]
    p_dis    = params["max_discharge_kw"]
    eta_ch   = params["eta_ch"]
    eta_dis  = params["eta_dis"]
    soc_init = params["initial_soc_kwh"]
    soc_end  = params["final_soc_kwh"]
    dt       = params["dt_hours"]
    tol      = 1e-4        # numerical tolerance for solver precision

    checks = {}

    # ── (1) SOC lower bound ──
    soc_min = results_df["soc_kwh"].min()
    checks["soc_lower_bound"] = {
        "pass": bool(soc_min >= -tol),
        "detail": f"min SOC = {soc_min:.4f} kWh  (limit ≥ 0)",
    }

    # ── (2) SOC upper bound ──
    soc_max = results_df["soc_kwh"].max()
    checks["soc_upper_bound"] = {
        "pass": bool(soc_max <= cap + tol),
        "detail": f"max SOC = {soc_max:.4f} kWh  (limit ≤ {cap})",
    }

    # ── (3) Charge power bound ──
    ch_max = results_df["charge_kw"].max()
    checks["charge_power_bound"] = {
        "pass": bool(ch_max <= p_ch + tol),
        "detail": f"max charge = {ch_max:.4f} kW  (limit ≤ {p_ch})",
    }

    # ── (4) Discharge power bound ──
    dis_max = results_df["discharge_kw"].max()
    checks["discharge_power_bound"] = {
        "pass": bool(dis_max <= p_dis + tol),
        "detail": f"max discharge = {dis_max:.4f} kW  (limit ≤ {p_dis})",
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

    # ── (7) Profit consistency: postprocess total ≈ solver objective ──
    post_profit = results_df["net_profit_gbp"].sum()
    obj_profit  = summary["solver_objective_gbp"]
    profit_diff = abs(post_profit - obj_profit)
    checks["profit_consistency"] = {
        "pass": bool(profit_diff < 0.02),
        "detail": (f"Σ net_profit = £{post_profit:.4f}, "
                   f"solver obj = £{obj_profit:.4f}, "
                   f"diff = £{profit_diff:.4f}"),
    }

    # ── (8) No simultaneous charging and discharging ──
    simult = int(((results_df["charge_kw"] > tol)
                  & (results_df["discharge_kw"] > tol)).sum())
    checks["no_simultaneous_ch_dis"] = {
        "pass": simult == 0,
        "detail": f"{simult} hours with simultaneous charge+discharge",
    }

    # ── (9) SOC dynamics cross-check ──
    # Recompute SOC from charge/discharge using the same formula as the LP,
    # then compare to the solver's SOC column.
    ch  = results_df["charge_kw"].values
    dis = results_df["discharge_kw"].values
    N   = len(results_df)
    soc_recomputed = np.empty(N)
    for t in range(N):
        prev = soc_init if t == 0 else soc_recomputed[t - 1]
        soc_recomputed[t] = prev + eta_ch * ch[t] * dt - dis[t] * dt / eta_dis
    max_soc_err = float(np.max(np.abs(soc_recomputed - results_df["soc_kwh"].values)))
    checks["soc_dynamics_crosscheck"] = {
        "pass": bool(max_soc_err < tol),
        "detail": f"max |recomputed − solver| = {max_soc_err:.6f} kWh",
    }

    # ── Print summary ──
    print("══════════════════ VERIFICATION ══════════════════")
    all_pass = True
    for name, res in checks.items():
        tag = "PASS" if res["pass"] else "FAIL"
        if not res["pass"]:
            all_pass = False
        print(f"  [{tag}]  {name:30s}  {res['detail']}")
    print("──────────────────────────────────────────────────")
    overall = "ALL CHECKS PASSED" if all_pass else "** SOME CHECKS FAILED **"
    print(f"  Overall: {overall}")
    print("══════════════════════════════════════════════════\n")

    return checks


# ═══════════════════════════════════════════════════════════════════════════════
# 5. plot_results
# ═══════════════════════════════════════════════════════════════════════════════
def plot_results(results_df: pd.DataFrame, output_dir: str) -> None:
    """
    Create and save three figures suitable for inclusion in a report.

    Figures:
        fig_price.png            – day-ahead electricity price
        fig_charge_discharge.png – battery power schedule
        fig_soc.png              – state-of-charge trajectory
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    ts = results_df["timestamp"]

    def _format_ax(ax, ylabel: str, title: str):
        """Apply consistent formatting to each subplot."""
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.xaxis.set_major_locator(mdates.AutoDateLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
        ax.tick_params(axis="x", rotation=45)
        ax.grid(True, alpha=0.25, linewidth=0.5)
        ax.legend(loc="best", fontsize=9)

    # ── (a) Day-ahead price ──
    fig1, ax1 = plt.subplots(figsize=(13, 3.5))
    ax1.plot(ts, results_df["price_gbp_per_mwh"],
             linewidth=0.45, color="tab:blue", label="Day-ahead price (£/MWh)")
    _format_ax(ax1, "Price (£/MWh)", "Day-Ahead Electricity Price")
    fig1.tight_layout()
    fig1.savefig(out / "fig_price.png", dpi=150)
    plt.close(fig1)

    # ── (b) Charge / discharge schedule ──
    fig2, ax2 = plt.subplots(figsize=(13, 3.5))
    ax2.fill_between(ts, results_df["charge_kw"], step="mid",
                     alpha=0.55, color="tab:green", label="Charge (kW)")
    ax2.fill_between(ts, -results_df["discharge_kw"], step="mid",
                     alpha=0.55, color="tab:red", label="Discharge (kW)")
    ax2.axhline(0, color="k", linewidth=0.4)
    _format_ax(ax2, "Power (kW)",
               "Battery Charge (+) / Discharge (−) Schedule")
    fig2.tight_layout()
    fig2.savefig(out / "fig_charge_discharge.png", dpi=150)
    plt.close(fig2)

    # ── (c) State of charge ──
    cap = results_df["soc_kwh"].max()  # use actual max for axis
    fig3, ax3 = plt.subplots(figsize=(13, 3.5))
    ax3.plot(ts, results_df["soc_kwh"],
             linewidth=0.7, color="tab:purple", label="SOC (kWh)")
    ax3.axhline(0,   color="grey", ls="--", lw=0.4, label="SOC = 0 kWh")
    ax3.axhline(cap, color="grey", ls="--", lw=0.4, label=f"SOC = {cap:.0f} kWh")
    ax3.set_ylim(-50, cap * 1.06)
    _format_ax(ax3, "State of Charge (kWh)",
               "Battery State of Charge Over Time")
    fig3.tight_layout()
    fig3.savefig(out / "fig_soc.png", dpi=150)
    plt.close(fig3)

    print(f"[plot_results] Saved 3 figures to {out}/")


# ═══════════════════════════════════════════════════════════════════════════════
# 6. save_outputs
# ═══════════════════════════════════════════════════════════════════════════════
def save_outputs(results_df: pd.DataFrame, summary: dict,
                 verification: dict, output_dir: str) -> None:
    """
    Save the three output CSV files required for the coursework submission.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # (a) Hourly results
    p1 = out / "results_caseB.csv"
    results_df.to_csv(p1, index=False)

    # (b) Summary metrics (single-row CSV for easy reading)
    p2 = out / "summary_caseB.csv"
    pd.DataFrame([summary]).to_csv(p2, index=False)

    # (c) Verification checks
    rows = [{"check": k, "pass": v["pass"], "detail": v["detail"]}
            for k, v in verification.items()]
    p3 = out / "verification_caseB.csv"
    pd.DataFrame(rows).to_csv(p3, index=False)

    print(f"[save_outputs] Saved:  {p1.name},  {p2.name},  {p3.name}")


# ═══════════════════════════════════════════════════════════════════════════════
# 7. main
# ═══════════════════════════════════════════════════════════════════════════════
def main() -> None:
    """
    Entry point.  Wires together the full data → optimise → verify → plot
    pipeline and prints a clean console summary.
    """
    # ── Configuration ──
    filepath   = "caseB_grid_battery_market_hourly.xlsx"
    output_dir = "."
    params     = DEFAULT_PARAMS.copy()

    print("=" * 60)
    print("  Case B – Grid-Scale Battery Arbitrage (Base Version)")
    print("=" * 60)
    print(f"  Battery: {params['capacity_kwh']} kWh / "
          f"{params['max_charge_kw']} kW")
    print(f"  Efficiency: charge {params['eta_ch']}, "
          f"discharge {params['eta_dis']}, "
          f"round-trip {params['eta_ch'] * params['eta_dis']:.4f}")
    print(f"  SOC: initial = {params['initial_soc_kwh']} kWh, "
          f"final = {params['final_soc_kwh']} kWh")
    print("=" * 60)

    # ── Pipeline ──
    df               = load_data(filepath)
    solution         = build_and_solve_model(df, params)
    results, summary = postprocess_results(df, solution, params)
    verification     = run_verification(results, summary, params)
    plot_results(results, output_dir)
    save_outputs(results, summary, verification, output_dir)

    print("\nDone.  Inspect results_caseB.csv and the three figures.\n")


if __name__ == "__main__":
    main()
