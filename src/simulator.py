"""M4 - Inventory simulator (the fitness function's engine).

Takes ONE replenishment plan (how many cases to order for every store x item x day
of a 14-day window) and plays it through MANY demand scenarios, day by day, to find
out what would have happened: sales, waste, lost sales, profit.

The optimiser (NSGA-II, next module) calls this thousands of times. Its three
objectives are computed here, all to be MINIMISED:

    f1 = -(expected profit)                 -> "make money"
    f2 = expected waste cost                -> "throw away less"
    f3 = CVaR of loss (mean of the worst 10% of scenarios' losses) -> "survive bad luck"

Daily routine (every store x item cell, every scenario)
-------------------------------------------------------
 1. Morning: the ordered cases arrive (cases x case_pack units, age 0, full shelf life).
 2. Customers come. Stock is sold OLDEST FIRST (FIFO). Demand that cannot be met is lost.
 3. Evening: stock that has reached the end of its shelf life is thrown away (waste).
    The rest gets one day older.
 4. After the last day, leftover stock is valued at cost x (remaining shelf life / shelf life).

Money:  profit = revenue - purchase cost - transport - lost-sale penalty + leftover value
        (waste is NOT subtracted again: its cost is already inside the purchase cost.
         It is reported separately as the second objective.)

Constraints (enforced by repair(), so the optimiser never wastes time on illegal plans)
    depot supply per item per day, truck capacity per store per day, budget per window.

All assumptions live in the Economics dataclass below - change them there.

Run from the project root (after data_prep.py, forecaster.py and scenarios.py):
    python src/simulator.py
"""
import argparse
import math
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pandas as pd

import forecaster as fc
import scenarios as sc

RESULTS_DIR = Path("results")
Q_INDEX = {q: i for i, q in enumerate(fc.QUANTILES)}


@dataclass
class Economics:
    """Every business assumption in one place (assumed - M5 has no costs or shelf lives)."""
    shelf_life: int = 3          # days a unit can be sold, including the day it arrives
    cost_frac: float = 0.70      # unit purchase cost as a share of the selling price
    penalty_frac: float = 0.25   # goodwill penalty per unmet unit, share of selling price
    transport_frac: float = 0.05  # transport cost per delivered unit, share of selling price
    case_pack: int = 6           # units per case (the GA orders whole cases)
    truck_factor: float = 1.25   # truck capacity = this x a store's typical daily demand
    depot_factor: float = 1.15   # depot supply = this x an item's typical chain-wide daily demand
    budget_factor: float = 1.10  # budget = this x cost of ordering the median forecast
    cvar_alpha: float = 0.90     # CVaR looks at the worst (1 - alpha) share of scenarios
    upper_factor: float = 1.25   # a gene may not exceed this x q95 (in cases)


@dataclass
class Problem:
    """Everything the simulator and optimiser need to know about one 14-day window."""
    econ: Economics
    stores: list
    items: list
    dates: list
    price: np.ndarray            # (ns, ni, nd) selling price on each day
    cost: np.ndarray             # (ns, ni) purchase cost per unit
    transport: np.ndarray        # (ns, ni) transport cost per unit
    truck_cap: np.ndarray        # (ns,) max cases per store per day
    depot_cap: np.ndarray        # (ni,) max cases per item per day (all stores together)
    budget: float                # max purchase cost per window
    q: np.ndarray                # (ns, ni, nd, 7) forecast quantiles
    upper: np.ndarray            # (ns, ni, nd) max cases a gene may take
    actual: np.ndarray           # (ns, ni, nd) real units sold (0 where the item was unavailable)
    available: np.ndarray        # (ns, ni, nd) bool

    @property
    def shape(self):
        return self.price.shape


# ----------------------------------------------------------------------------
# Building the problem for one window
# ----------------------------------------------------------------------------
def build_problem(window, data, econ=None):
    """window: forecast rows for one 14-day window; data: the full cleaned M5 subset."""
    econ = econ or Economics()
    w, stores, items, dates, q = sc.window_cubes(window)
    ns, ni, nd = len(stores), len(items), len(dates)
    start = min(dates)

    hist = data[(data["date"] < start) & data["store_id"].isin(stores) & data["item_id"].isin(items)]
    if hist.empty:
        raise ValueError("No history before the window - cannot set reference prices or capacities.")
    grp = hist.groupby(["store_id", "item_id"])
    ref_price = grp["sell_price"].median().unstack().reindex(index=stores, columns=items)
    avail_hist = hist[hist["unavailable"] == 0]
    mean_units = (avail_hist.groupby(["store_id", "item_id"])["units"].mean().unstack()
                  .reindex(index=stores, columns=items))
    mean_units = mean_units.fillna(grp["units"].mean().unstack().reindex(index=stores, columns=items)).fillna(0.0)
    ref = ref_price.to_numpy(float)
    if np.isnan(ref).any():
        raise ValueError("Some store x item series has no price history.")
    mu = mean_units.to_numpy(float)

    # price per day inside the window (fall back to the reference price if missing)
    pw = data[data["date"].isin(dates) & data["store_id"].isin(stores) & data["item_id"].isin(items)]
    pw = pw.sort_values(["store_id", "item_id", "date"])
    price = np.repeat(ref[:, :, None], nd, axis=2)
    if len(pw) == ns * ni * nd:
        p = pw["sell_price"].to_numpy(float).reshape(ns, ni, nd)
        price = np.where(np.isnan(p), price, p)

    # actual outcome for the backtest replay
    wa = w["units"].to_numpy(float).reshape(ns, ni, nd)
    unavail = w["unavailable"].to_numpy().reshape(ns, ni, nd).astype(bool)
    actual = np.where(unavail, 0, wa)

    pack = econ.case_pack
    cost = econ.cost_frac * ref
    transport = econ.transport_frac * ref
    truck_cap = np.floor(econ.truck_factor * mu.sum(axis=1) / pack).astype(int)
    depot_cap = np.floor(econ.depot_factor * mu.sum(axis=0) / pack).astype(int)
    median = q[..., Q_INDEX[0.50]]
    budget = float(econ.budget_factor * (median * cost[:, :, None]).sum())
    upper = np.maximum(1, np.ceil(econ.upper_factor * q[..., -1] / pack)).astype(int)
    return Problem(econ, stores, items, dates, price, cost, transport,
                   np.maximum(truck_cap, 1), np.maximum(depot_cap, 1), budget, q, upper,
                   actual, ~unavail)


# ----------------------------------------------------------------------------
# The simulation itself
# ----------------------------------------------------------------------------
def _simulate_block(plans, demand, pb):
    """plans (P, ns, ni, nd) cases; demand (N, ns, ni, nd) units. Returns dict of (P, N) arrays."""
    P, N = plans.shape[0], demand.shape[0]
    ns, ni, nd = pb.shape
    L, pack = pb.econ.shelf_life, pb.econ.case_pack
    inv = np.zeros((P, N, ns, ni, L), dtype=np.int64)
    zero = lambda: np.zeros((P, N))
    revenue, purchase, transport, penalty = zero(), zero(), zero(), zero()
    sold_u, lost_u, waste_u, waste_c, ordered_u = zero(), zero(), zero(), zero(), zero()
    cost, trans = pb.cost[None, None], pb.transport[None, None]

    for t in range(nd):
        arrive = plans[:, None, :, :, t].astype(np.int64) * pack            # (P,1,ns,ni)
        inv[..., 0] += arrive
        ordered_u += np.broadcast_to(arrive, (P, N, ns, ni)).sum(axis=(2, 3))
        purchase += (arrive * cost).sum(axis=(2, 3))
        transport += (arrive * trans).sum(axis=(2, 3))

        rem = np.broadcast_to(demand[None, :, :, :, t], (P, N, ns, ni)).astype(np.int64).copy()
        sold = np.zeros_like(rem)
        for a in range(L - 1, -1, -1):                                        # oldest first
            take = np.minimum(inv[..., a], rem)
            inv[..., a] -= take
            rem -= take
            sold += take
        price_t = pb.price[None, None, :, :, t]
        revenue += (sold * price_t).sum(axis=(2, 3))
        penalty += (rem * pb.econ.penalty_frac * price_t).sum(axis=(2, 3))
        sold_u += sold.sum(axis=(2, 3))
        lost_u += rem.sum(axis=(2, 3))

        expired = inv[..., L - 1]                                             # reached end of life
        waste_u += expired.sum(axis=(2, 3))
        waste_c += (expired * cost).sum(axis=(2, 3))
        inv[..., 1:] = inv[..., :-1].copy()                                   # everything ages a day
        inv[..., 0] = 0

    # leftover stock (ages 1..L-1 after the final shift) valued at cost x remaining life share
    terminal, left_u = zero(), zero()
    for a in range(1, L):
        terminal += (inv[..., a] * cost).sum(axis=(2, 3)) * (L - a) / L
        left_u += inv[..., a].sum(axis=(2, 3))
    profit = revenue - purchase - transport - penalty + terminal
    return dict(profit=profit, revenue=revenue, purchase=purchase, transport=transport, penalty=penalty,
                terminal=terminal, sold_units=sold_u, lost_units=lost_u, waste_units=waste_u,
                waste_cost=waste_c, leftover_units=left_u, ordered_units=ordered_u)


def simulate(plans, demand, pb, max_cells=6_000_000):
    """Evaluate every plan on every scenario.

    plans:  (P, ns, ni, nd) integer cases (or (ns, ni, nd) for one plan)
    demand: (N, ns, ni, nd) integer units
    Returns a dict of (P, N) arrays (profit, waste_cost, lost_units, ...), plus 'fill_rate'.
    Big jobs are processed in chunks to bound memory.
    """
    plans = np.asarray(plans)
    if plans.ndim == 3:
        plans = plans[None]
    demand = np.asarray(demand)
    if demand.ndim == 3:
        demand = demand[None]
    P, N = plans.shape[0], demand.shape[0]
    ns, ni, nd = pb.shape
    if plans.shape[1:] != (ns, ni, nd) or demand.shape[1:] != (ns, ni, nd):
        raise ValueError("plans/demand shape does not match the problem.")
    per_pair = ns * ni * pb.econ.shelf_life
    n_chunk = max(1, min(N, max_cells // max(1, P * per_pair)))
    p_chunk = P
    if n_chunk == 1 and P * per_pair > max_cells:
        p_chunk = max(1, max_cells // per_pair)
    out = None
    for p0 in range(0, P, p_chunk):
        row = None
        for n0 in range(0, N, n_chunk):
            r = _simulate_block(plans[p0:p0 + p_chunk], demand[n0:n0 + n_chunk], pb)
            row = r if row is None else {k: np.concatenate([row[k], r[k]], axis=1) for k in r}
        out = row if out is None else {k: np.concatenate([out[k], row[k]], axis=0) for k in row}
    out["fill_rate"] = out["sold_units"] / np.maximum(out["sold_units"] + out["lost_units"], 1)
    return out


def objectives(res, alpha=0.90):
    """(P, 3) array [-mean profit, mean waste cost, CVaR of loss] - all to be minimised."""
    profit = res["profit"]
    N = profit.shape[1]
    k = max(1, math.ceil((1 - alpha) * N))
    worst = np.partition(profit, k - 1, axis=1)[:, :k]           # k smallest profits
    return np.column_stack([-profit.mean(axis=1), res["waste_cost"].mean(axis=1), -worst.mean(axis=1)])


def replay(plans, pb):
    """Score plans against what REALLY happened in the window (a single 'scenario')."""
    return simulate(plans, pb.actual[None].astype(np.int64), pb)


# ----------------------------------------------------------------------------
# Constraints
# ----------------------------------------------------------------------------
def spend(plans, pb):
    """Purchase cost of each plan, shape (P,)."""
    plans = np.asarray(plans)
    if plans.ndim == 3:
        plans = plans[None]
    return (plans * pb.econ.case_pack * pb.cost[None, :, :, None]).sum(axis=(1, 2, 3))


def violations(plans, pb, tol=1e-6):
    """Count constraint breaches per plan: dict of (P,) arrays for depot, truck, budget."""
    plans = np.asarray(plans)
    if plans.ndim == 3:
        plans = plans[None]
    depot = (plans.sum(axis=1) > pb.depot_cap[None, :, None]).sum(axis=(1, 2))
    truck = (plans.sum(axis=2) > pb.truck_cap[None, :, None]).sum(axis=(1, 2))
    budget = (spend(plans, pb) > pb.budget + tol).astype(int)
    return {"depot": depot, "truck": truck, "budget": budget}


def _shrink(x, f):
    """Scale genes by f (<=1) and floor to whole cases (the 1e-9 absorbs float noise like 9.9999999)."""
    return np.floor(x * f + 1e-9).astype(np.int64) if (f < 1).any() else x


def repair(plans, pb):
    """Make plans legal without ever ordering MORE than the plan asked for.

    1. Clip every gene to [0, upper].
    2. Depot: if an item's total over all stores on a day exceeds supply, scale those genes down.
    3. Truck: if a store's total over all items on a day exceeds capacity, scale those genes down.
    4. Budget: if the whole plan costs too much, scale every gene down.
    Scaling floors to whole cases. Each step only lowers genes, so earlier steps stay satisfied.
    """
    single = np.asarray(plans).ndim == 3
    x = np.asarray(plans, dtype=np.int64)
    if single:
        x = x[None]
    x = np.clip(x, 0, pb.upper[None])

    tot = x.sum(axis=1, keepdims=True)                                      # (P,1,ni,nd)
    cap = pb.depot_cap[None, None, :, None]
    f = np.where(tot > cap, cap / np.maximum(tot, 1), 1.0)
    x = _shrink(x, f)

    tot = x.sum(axis=2, keepdims=True)                                      # (P,ns,1,nd)
    cap = pb.truck_cap[None, :, None, None]
    f = np.where(tot > cap, cap / np.maximum(tot, 1), 1.0)
    x = _shrink(x, f)

    s = spend(x, pb)
    f = np.where(s > pb.budget, pb.budget / np.maximum(s, 1e-12), 1.0)[:, None, None, None]
    x = _shrink(x, f)
    return x[0] if single else x


# ----------------------------------------------------------------------------
# Baseline plans and the command-line report
# ----------------------------------------------------------------------------
def quantile_plan(pb, level):
    """Order the forecast quantile `level` (0.25, 0.5, ...) rounded to whole cases."""
    return np.rint(pb.q[..., Q_INDEX[level]] / pb.econ.case_pack).astype(np.int64)


def summarise(name, plans_raw, plans_fixed, res, rep, pb):
    obj = objectives(res, pb.econ.cvar_alpha)
    asked = plans_raw.sum()
    kept = plans_fixed.sum()
    return {
        "plan": name,
        "exp_profit": -obj[0, 0],
        "exp_waste_cost": obj[0, 1],
        "cvar_loss": obj[0, 2],
        "fill_rate": res["fill_rate"].mean(),
        "waste_share": (res["waste_units"] / np.maximum(res["ordered_units"], 1)).mean(),
        "cases_cut_by_repair": 1 - kept / max(asked, 1),
        "spend_vs_budget": float(spend(plans_fixed, pb)[0] / pb.budget),
        "real_profit": rep["profit"][0, 0],
        "real_waste_cost": rep["waste_cost"][0, 0],
        "real_fill_rate": rep["fill_rate"][0, 0],
    }


def main(n_scenarios=200, seed=42, window_index=0):
    data = pd.read_csv(fc.DATA_PATH, parse_dates=["date"])
    forecasts = pd.read_csv(fc.FORECAST_PATH, parse_dates=["date"])
    params = sc.load_params()
    start, window = list(sc.plan_windows(forecasts))[window_index]
    pb = build_problem(window, data)
    ns, ni, nd = pb.shape
    print(f"Window starting {start.date()}: {ns} stores x {ni} items x {nd} days = {ns * ni * nd} genes")
    print("Assumptions:", asdict(pb.econ))
    print(f"Truck capacity (cases/store/day): {pb.truck_cap.min()}-{pb.truck_cap.max()}; "
          f"depot (cases/item/day): {pb.depot_cap.min()}-{pb.depot_cap.max()}; budget {pb.budget:,.0f}")

    scen = sc.generate_scenarios(window, params, n_scenarios=n_scenarios, seed=seed)
    names = ["zero", "q25", "q50", "q75", "q90"]
    raw = [np.zeros((ns, ni, nd), dtype=np.int64)] + [quantile_plan(pb, l) for l in (0.25, 0.5, 0.75, 0.90)]
    fixed = [repair(p, pb) for p in raw]
    print("\nConstraint breaches BEFORE repair (cells over limit; budget 1 = over):")
    for n, p in zip(names, raw):
        v = violations(np.clip(p, 0, pb.upper), pb)
        print(f"  {n:>5}: depot {v['depot'][0]}, truck {v['truck'][0]}, budget {v['budget'][0]}")

    res = simulate(np.stack(fixed), scen.demand, pb)
    rep = replay(np.stack(fixed), pb)
    rows = []
    for i, n in enumerate(names):
        one = {k: v[i:i + 1] for k, v in res.items()}
        r1 = {k: v[i:i + 1] for k, v in rep.items()}
        rows.append(summarise(n, raw[i], fixed[i], one, r1, pb))
    table = pd.DataFrame(rows).set_index("plan")
    with pd.option_context("display.width", 200, "display.float_format", "{:,.3f}".format):
        print(f"\nBaseline plans over {n_scenarios} scenarios (and replayed on real demand):")
        print(table.T)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(RESULTS_DIR / "simulator_baselines.csv")
    print(f"\nSaved {RESULTS_DIR / 'simulator_baselines.csv'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenarios", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--window", type=int, default=0, help="which 14-day test window (0-3)")
    args = parser.parse_args()
    main(args.scenarios, args.seed, args.window)