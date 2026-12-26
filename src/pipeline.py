"""M7 - End-to-end prototype: from the raw data to a recommended replenishment plan.

One command runs every stage in order (skipping stages whose outputs already exist), then asks the optimiser for
plans for one 14-day window and writes the plan you prefer as a readable table:

    data_prep.py -> forecaster.py -> scenarios.py -> optimiser (NSGA-II) -> chosen order plan

    python src/pipeline.py                                  # window 0, "upgrade" plan
    python src/pipeline.py --window 2 --preference risk     # upgrade | balanced | profit | waste | risk
    python src/pipeline.py --gens 30 --pop 40               # quick demo for the viva (about 2 minutes)
    python src/pipeline.py --force                          # redo every stage from the raw data
    python src/pipeline.py --preference profit              # same settings: reuses the saved search, takes seconds

Raw M5 files must be in data/raw (calendar.csv, sell_prices.csv, sales_train_evaluation.csv).

Outputs (in results/):
    recommended_plan_w<k>_<preference>.csv    store, item, date, cases to order, units, forecast median and q90
    recommended_front_w<k>.csv                every non-dominated plan's expected profit, waste cost and risk
    recommended_summary_w<k>_<preference>.txt the same summary that is printed
"""
import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import forecaster as fc
import optimiser as op
import scenarios as sc
import simulator as sm

PREFERENCES = ("upgrade", "balanced", "profit", "waste", "risk")
HELD_OUT_SEED = op.HELD_OUT_BASE + 7000          # unseen scenarios for judging the final plans


# ----------------------------------------------------------------------------
# Stages
# ----------------------------------------------------------------------------
def stages(root="."):
    """(script, outputs that prove the stage is done)."""
    r = Path(root)
    return [
        ("data_prep.py", [r / "data/processed/m5_subset.csv"]),
        ("forecaster.py", [r / "data/processed/forecasts_test.csv", r / "models/quantile_models.joblib"]),
        ("scenarios.py", [r / "models/scenario_params.json"]),
    ]


def pending_stages(root=".", force=False):
    return [name for name, outputs in stages(root) if force or not all(o.exists() for o in outputs)]


def run_stages(root=".", force=False):
    todo = pending_stages(root, force)
    if not todo:
        print("All earlier stages already done (use --force to redo them).")
    # once a stage reruns, everything after it must rerun too
    first = [n for n, _ in stages(root)].index(todo[0]) if todo else None
    for name, _ in stages(root)[first:] if todo else []:
        print(f"\n=== running {name} ===", flush=True)
        script = Path(root) / "src" / name
        result = subprocess.run([sys.executable, str(script)], cwd=root)
        if result.returncode != 0:
            raise SystemExit(f"Stage {name} failed. Check the message above "
                             f"(for data_prep.py the raw M5 files must be in data/raw).")


# ----------------------------------------------------------------------------
# Choosing and presenting a plan
# ----------------------------------------------------------------------------
def choose_plan(front, preference, reference=None):
    """Index into `front` (rows = [-profit, waste, CVaR loss], all minimised) of the plan matching the preference.

    upgrade:  the most profitable plan that is no worse than `reference` (the "order the median" plan) on ALL
              three goals, i.e. a drop-in improvement. Falls back to "balanced" if no plan qualifies.
    balanced: closest to the ideal corner after scaling each goal to 0-1 (leans towards low waste, so it can
              earn less than simple rules; that is a deliberate trade, not an improvement).
    """
    if preference == "upgrade":
        if reference is None:
            raise ValueError("the upgrade preference needs a reference plan")
        ok = np.where((front <= np.asarray(reference) + 1e-9).all(axis=1))[0]
        if len(ok):
            return int(ok[np.argmin(front[ok, 0])])
        return choose_plan(front, "balanced")
    if preference == "profit":
        return int(np.argmin(front[:, 0]))
    if preference == "waste":
        return int(np.argmin(front[:, 1]))
    if preference == "risk":
        return int(np.argmin(front[:, 2]))
    if preference == "balanced":                       # closest to the ideal corner after scaling each goal to 0-1
        span = np.maximum(np.ptp(front, axis=0), 1e-9)
        return int(np.argmin(np.linalg.norm((front - front.min(axis=0)) / span, axis=1)))
    raise ValueError(f"preference must be one of {PREFERENCES}")


def plan_table(plan, pb):
    """The plan as a flat table: one row per store x item x day."""
    ns, ni, nd = pb.shape
    pack = pb.econ.case_pack
    s_idx, i_idx, d_idx = np.meshgrid(np.arange(ns), np.arange(ni), np.arange(nd), indexing="ij")
    return pd.DataFrame({
        "store_id": np.array(pb.stores)[s_idx.ravel()],
        "item_id": np.array(pb.items)[i_idx.ravel()],
        "date": pd.to_datetime(np.array(pb.dates)[d_idx.ravel()]).date,
        "cases": plan.ravel(),
        "units": plan.ravel() * pack,
        "forecast_median": pb.q[..., fc.QUANTILES.index(0.50)].ravel().round(1),
        "forecast_q90": pb.q[..., fc.QUANTILES.index(0.90)].ravel().round(1),
    })


def search_front(pb, window, params, pop_size=100, generations=150, n_scenarios=40, held_out=1000, seed=0,
                 verbose=True):
    """Run the optimiser and return the non-dominated plans, re-scored on unseen scenarios: (plans, front)."""
    def scenario_fn(gen):
        return sc.generate_scenarios(window, params, n_scenarios, seed=seed * 10_000 + gen).demand

    pop, _, _ = op.optimise(pb, scenario_fn, pop_size, generations, seed, verbose=verbose)
    demand_h = sc.generate_scenarios(window, params, held_out, seed=HELD_OUT_SEED).demand
    obj = sm.objectives(sm.simulate(pop, demand_h, pb), pb.econ.cvar_alpha)
    keep = op.pareto_subset(obj)
    return pop[keep], obj[keep]


def present_plan(pb, window, params, plans, front, preference="upgrade", held_out=1000):
    """Pick a plan from the front by preference and compare it with simple rules. Cheap: no optimisation."""
    demand_h = sc.generate_scenarios(window, params, held_out, seed=HELD_OUT_SEED).demand
    q50_plan = sm.repair(op.level_plan(pb, 0.50), pb)
    q50_obj = sm.objectives(sm.simulate(q50_plan[None], demand_h, pb), pb.econ.cvar_alpha)[0]
    pick = choose_plan(front, preference, reference=q50_obj)
    plan = plans[pick]
    note = ""
    if preference == "upgrade" and not (front[pick] <= q50_obj + 1e-9).all():
        note = ("No plan on the front was at least as good as ordering the median on all three goals, "
                "so the balanced plan was used instead.")
    viol = sm.violations(plan[None], pb)
    if any(int(v[0]) for v in viol.values()):
        raise RuntimeError(f"The chosen plan breaks a constraint: {viol}")

    refs = {"order the median forecast (q50)": q50_plan,
            "order the 75% forecast (q75)": sm.repair(op.level_plan(pb, 0.75), pb)}
    compare = {}
    for name, p in {"recommended plan": plan, **refs}.items():
        r = sm.simulate(p[None], demand_h, pb)
        o = sm.objectives(r, pb.econ.cvar_alpha)[0]
        rep = sm.replay(p[None], pb)
        compare[name] = dict(profit=-o[0], waste=o[1], bad_luck_profit=-o[2], fill=float(r["fill_rate"].mean()),
                             real_profit=float(rep["profit"][0, 0]), real_waste=float(rep["waste_cost"][0, 0]))
    ns, ni, nd = pb.shape
    util = dict(
        spend_vs_budget=float(sm.spend(plan[None], pb)[0] / pb.budget),
        busiest_truck_day=float((plan.sum(axis=1) / pb.truck_cap[:, None]).max()),
        busiest_depot_day=float((plan.sum(axis=0) / pb.depot_cap[:, None]).max()))
    return dict(plan=plan, table=plan_table(plan, pb), front=front, pick=pick, compare=compare, util=util, note=note,
                n_front=len(front), cases=int(plan.sum()), cells=ns * ni * nd)


def recommend_from(pb, window, params, preference="upgrade", pop_size=100, generations=150, n_scenarios=40,
                   held_out=1000, seed=0, verbose=True):
    """Optimise one window, pick a plan by preference, and return everything needed to present it."""
    plans, front = search_front(pb, window, params, pop_size, generations, n_scenarios, held_out, seed, verbose)
    return present_plan(pb, window, params, plans, front, preference, held_out)


def summary_text(out, window_index, start, preference, pb):
    c = out["compare"]
    lines = [f"Recommended plan for the 14 days starting {pd.Timestamp(start).date()} (window {window_index}), "
             f"preference: {preference}",
             f"The optimiser found {out['n_front']} non-dominated plans; this is row {out['pick'] + 1} of "
             f"the front file.",
             f"It orders {out['cases']:,} cases ({out['cases'] * pb.econ.case_pack:,} units) across {out['cells']:,} "
             f"store-item-day cells.",
             "", "Judged on unseen scenarios (and replayed on what really happened):",
             f"{'':34}{'exp. profit':>13}{'waste cost':>12}{'worst-10% profit':>18}{'fill rate':>11}{'real profit':>13}{'real waste':>12}"]
    for name, v in c.items():
        lines.append(f"{name:34}{v['profit']:>13,.0f}{v['waste']:>12,.0f}{v['bad_luck_profit']:>18,.0f}"
                     f"{v['fill']:>11.1%}{v['real_profit']:>13,.0f}{v['real_waste']:>12,.0f}")
    u = out["util"]
    lines += ["", "Constraints (all satisfied):",
              f"  purchase spend is {u['spend_vs_budget']:.0%} of the budget",
              f"  busiest store-day uses {u['busiest_truck_day']:.0%} of truck capacity",
              f"  busiest item-day uses {u['busiest_depot_day']:.0%} of depot supply"]
    if out.get("note"):
        lines += ["", "Note: " + out["note"]]
    return "\n".join(lines)


def main(window_index=0, preference="upgrade", pop_size=100, generations=150, n_scenarios=40, held_out=1000,
         seed=0, force=False, root=".", fresh=False):
    run_stages(root, force)
    data = pd.read_csv(fc.DATA_PATH, parse_dates=["date"])
    forecasts = pd.read_csv(fc.FORECAST_PATH, parse_dates=["date"])
    params = sc.load_params()
    windows = list(sc.plan_windows(forecasts))
    if not 0 <= window_index < len(windows):
        raise SystemExit(f"--window must be between 0 and {len(windows) - 1}")
    start, window = windows[window_index]
    pb = sm.build_problem(window, data)
    print(f"\n=== optimising window {window_index} ({pd.Timestamp(start).date()}): {np.prod(pb.shape)} order quantities ===")
    results = Path("results")
    results.mkdir(exist_ok=True)
    cache = results / f"front_cache_w{window_index}_p{pop_size}_g{generations}_n{n_scenarios}_h{held_out}_s{seed}.npz"
    if cache.exists() and not fresh:
        z = np.load(cache)
        plans, front = z["plans"].astype(np.int64), z["front"]
        print(f"Reusing the saved search ({cache.name}): changing the preference needs no new optimisation. "
              f"Use --fresh to search again.")
    else:
        plans, front = search_front(pb, window, params, pop_size, generations, n_scenarios, held_out, seed)
        np.savez_compressed(cache, plans=plans.astype(np.int32), front=front)
    out = present_plan(pb, window, params, plans, front, preference, held_out)

    tag = f"w{window_index}_{preference}"
    out["table"].to_csv(results / f"recommended_plan_{tag}.csv", index=False)
    pd.DataFrame({"exp_profit": -out["front"][:, 0], "exp_waste_cost": out["front"][:, 1],
                  "worst10pct_profit": -out["front"][:, 2]}).to_csv(results / f"recommended_front_w{window_index}.csv", index=False)
    text = summary_text(out, window_index, start, preference, pb)
    (results / f"recommended_summary_{tag}.txt").write_text(text + "\n")
    print("\n" + text)
    print(f"\nSaved results/recommended_plan_{tag}.csv, recommended_front_w{window_index}.csv "
          f"and recommended_summary_{tag}.txt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--window", type=int, default=0)
    parser.add_argument("--preference", choices=PREFERENCES, default="upgrade")
    parser.add_argument("--pop", type=int, default=100)
    parser.add_argument("--gens", type=int, default=150)
    parser.add_argument("--scenarios", type=int, default=40)
    parser.add_argument("--heldout", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--force", action="store_true", help="redo the earlier stages (data, forecaster, scenarios)")
    parser.add_argument("--fresh", action="store_true", help="ignore the saved search and optimise again")
    a = parser.parse_args()
    main(a.window, a.preference, a.pop, a.gens, a.scenarios, a.heldout, a.seed, a.force, fresh=a.fresh)