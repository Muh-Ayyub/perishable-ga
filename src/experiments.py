"""M6 - Experiments: is the GA really better, and is the difference more than luck?

For every test window (4) and every random seed (default 5) it runs and scores:

    GA              NSGA-II (optimiser.py)
    Starting plans  the GA's own generation-0 population, with no evolution (ablation: "did evolution help?")
    Random search   the same number of plan evaluations as the GA, random plans, keep the non-dominated ones
    Simple plans    order forecast quantile q25 / q50 / q75 / q90   (one set per window, no randomness)
    ML policy       a gradient-boosting model trained to output the order quantity directly, at the
                    cost-based "critical ratio" level (one plan per window, no randomness)

Every method's final plans are re-scored on the SAME 500 unseen scenarios per window and replayed on what
really happened. One number per method and run = normalised hypervolume (bigger = better set of trade-offs).
A Wilcoxon signed-rank test then asks whether the GA's hypervolume beats each rival consistently.

A sixth method, "GA (no ML)", can be added afterwards WITHOUT rerunning anything: the same GA, but the demand
ranges come from a simple same-weekday-history baseline instead of the gradient-boosting forecaster.

Commands (run from the project root):
    python src/experiments.py prepare                       # trains the ML policy, scores the fixed plans (~2 min)
    python src/experiments.py run --windows 0 1 2 3         # the long part; resumable, safe to stop and restart
    python src/experiments.py runnoml --windows 0 1 2 3     # optional extra method (skips finished runs)
    python src/experiments.py runpure --windows 0 1 2 3 --seeds 0 1   # plain EA, no forecast help (optional)
    python src/experiments.py runsa --windows 0 1 2 3 --seeds 0 1     # simulated annealing rival (optional)
    python src/experiments.py runsa2 --windows 0 1 2 3 --seeds 0 1    # improved annealing (made after seeing runsa)
    python src/experiments.py runga2 --windows 0 1 2 3 --seeds 0 1    # GA that may also order low levels (extra row)
    python src/experiments.py runga3 --windows 0 1 2 3 --seeds 0 1    # extended GA: new operators, larger budget
    python src/experiments.py runga3p --windows 0 1 2 3 --seeds 0 1   # control: same larger budget, standard GA
    python src/experiments.py checknoml                     # sanity check of the no-ML variant (about 1 minute)
    python src/experiments.py analyse                       # tables, tests and plots from whatever has finished

To use several CPU cores, open one terminal per window and run e.g.  python src/experiments.py run --windows 2
"""
import argparse
import dataclasses
import json
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.ensemble import HistGradientBoostingRegressor

import forecaster as fc
import optimiser as op
import scenarios as sc
import simulator as sm

OUT_DIR = Path("results/experiments")
ML_PATH = fc.MODEL_DIR / "ml_newsvendor.joblib"
SETTINGS = dict(pop=60, gens=100, scenarios=40, heldout=500, conv_scenarios=60, conv_every=10)
SIMPLE_LEVELS = {"q25": 0.25, "q50": 0.50, "q75": 0.75, "q90": 0.90}
HELD_OUT_SEED = op.HELD_OUT_BASE + 5000      # + window index; training seeds are seed * 10_000 + generation
CONV_SEED = op.HELD_OUT_BASE + 6000
METHODS = ["GA", "Starting plans", "Random search", "Simple plans", "ML policy"]
NOML = "GA (no ML)"
PURE = "EA (no forecast)"
SA = "Simulated annealing"
SA2 = "Simulated annealing (improved)"
GA2 = "GA (lower levels)"
GA3 = "GA (extended)"
GA3P = "GA (longer, plain)"
EXT_DEFAULTS = dict(xpop=80, xgens=150, xscen=60)       # budget of the extended runs (about 3x the standard GA)


# ----------------------------------------------------------------------------
# The "basic ML" comparator: predict the order quantity directly
# ----------------------------------------------------------------------------
def critical_ratio(econ):
    """One-day newsvendor level: underage cost / (underage + overage cost), as shares of the price.

    Missing a sale costs the lost margin plus the penalty; an extra unit costs what we paid plus transport.
    (It ignores that leftovers can still sell tomorrow, so the true best level is a little higher.)
    """
    under = 1 - econ.cost_frac - econ.transport_frac + econ.penalty_frac
    over = econ.cost_frac + econ.transport_frac
    return under / (under + over)


_FEATURES = {}


def feature_table():
    """The full feature table, built once per process exactly as the forecaster builds it."""
    if "df" not in _FEATURES:
        df = fc.load_data()
        masks, info = fc.split_masks(df)
        df = fc.build_features(df, price_ref_end=info["valid_start"] - pd.Timedelta(days=1))
        _FEATURES.update(df=df, masks=masks)
    return _FEATURES["df"], _FEATURES["masks"]


def train_ml_policy(econ, path=ML_PATH, max_rounds=300):
    """One gradient-boosting model, trained with quantile loss at the critical ratio, on the training period."""
    alpha = critical_ratio(econ)
    df, masks = feature_table()
    train, valid = df[masks["train"]], df[masks["valid"]]
    model = HistGradientBoostingRegressor(
        loss="quantile", quantile=alpha, learning_rate=0.05, max_iter=max_rounds, max_leaf_nodes=63,
        min_samples_leaf=100, l2_regularization=1.0, categorical_features="from_dtype",
        early_stopping=False, random_state=fc.SEED)
    model.fit(train[fc.FEATURES], train["units"])
    scores = [fc.pinball(valid["units"].values, p, alpha) for p in model.staged_predict(valid[fc.FEATURES])]
    bundle = {"model": model, "rounds": int(np.argmin(scores)) + 1, "alpha": alpha}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp")
    joblib.dump(bundle, tmp)
    tmp.replace(path)
    print(f"ML policy trained: quantile {alpha:.2f}, {bundle['rounds']} rounds, validation pinball {min(scores):.4f}")
    return bundle


def load_ml_policy(econ, path=ML_PATH):
    if Path(path).exists():
        return joblib.load(path)
    return train_ml_policy(econ, path)


def ml_policy_plan(pb, bundle):
    """Whole cases to order = the model's predicted quantile for each store x item x day, then repaired."""
    df, _ = feature_table()
    rows = df[df["date"].isin(pb.dates) & df["store_id"].isin(pb.stores) & df["item_id"].isin(pb.items)]
    ns, ni, nd = pb.shape
    if len(rows) != ns * ni * nd:
        raise ValueError("Feature rows do not cover the window exactly.")
    for i, level in enumerate(bundle["model"].staged_predict(rows[fc.FEATURES]), start=1):
        if i == bundle["rounds"]:
            pred = np.clip(level, 0, None)
            break
    units = pred.reshape(ns, ni, nd)
    cases = np.rint(units / pb.econ.case_pack).astype(np.int64)
    return sm.repair(cases, pb)


# ----------------------------------------------------------------------------
# Scoring helpers
# ----------------------------------------------------------------------------
def held_out_eval(plans, pb, demand):
    """Score plans on unseen scenarios and on the real outcome."""
    res = sm.simulate(plans, demand, pb)
    rep = sm.replay(plans, pb)
    return {"obj": sm.objectives(res, pb.econ.cvar_alpha), "real_profit": rep["profit"][:, 0],
            "real_waste": rep["waste_cost"][:, 0], "fill": res["fill_rate"].mean(axis=1)}


def random_plans(pb, m, rng):
    """m random plans: a random overall order level per plan, jittered per store-item row, then repaired."""
    ns, ni, nd = pb.shape
    out = []
    for _ in range(m):
        base = rng.uniform(0.15, 0.95)
        lev = np.clip(base + rng.normal(0, 0.12, (ns, ni, 1)), 0.05, 0.95)
        out.append(op.level_plan(pb, lev))
    return sm.repair(np.stack(out), pb)


def random_search(pb, n_evals, cap, seed, demand, chunk=200):
    """Evaluate n_evals random plans on ONE fixed training batch; keep the non-dominated ones (at most cap)."""
    rng = np.random.default_rng(seed + 12_345)
    keep_p, keep_f = None, None
    done = 0
    while done < n_evals:
        m = min(chunk, n_evals - done)
        cand = random_plans(pb, m, rng)
        f = sm.objectives(sm.simulate(cand, demand, pb), pb.econ.cvar_alpha)
        P = cand if keep_p is None else np.concatenate([keep_p, cand])
        F = f if keep_f is None else np.concatenate([keep_f, f])
        idx = np.where(op.non_dominated_sort(F) == 0)[0]
        if len(idx) > cap:
            idx = idx[op.select_survivors(F[idx], cap)]
        keep_p, keep_f = P[idx], F[idx]
        done += m
    return keep_p, keep_f


def run_methods(pb, window, params, seed, s, demand_h, demand_conv):
    """Run GA, starting plans and random search for one window and seed; return arrays ready to save."""
    pop_n, gens = s["pop"], s["gens"]

    def scenario_fn(gen):
        return sc.generate_scenarios(window, params, s["scenarios"], seed=seed * 10_000 + gen).demand

    conv_gen, conv_obj = [], []

    def hook(gen, pop, F):
        if gen % s["conv_every"] == 0 or gen == gens:
            conv_gen.append(gen)
            conv_obj.append(sm.objectives(sm.simulate(pop, demand_conv, pb), pb.econ.cvar_alpha))

    t0 = time.time()
    pop, _, _ = op.optimise(pb, scenario_fn, pop_n, gens, seed, verbose=False, on_generation=hook)
    ga_seconds = time.time() - t0
    ga = held_out_eval(pop, pb, demand_h)

    start_pop = op.initial_population(pb, pop_n, np.random.default_rng(seed))   # identical to the GA's generation 0
    st = held_out_eval(start_pop, pb, demand_h)

    n_evals = pop_n + gens * 2 * pop_n                                          # the GA's evaluation budget
    t0 = time.time()
    train_batch = sc.generate_scenarios(window, params, s["scenarios"], seed=seed * 10_000 + 9_000).demand
    rs_plans, _ = random_search(pb, n_evals, pop_n, seed, train_batch)
    rs_seconds = time.time() - t0
    rs = held_out_eval(rs_plans, pb, demand_h)

    out = {"conv_gen": np.array(conv_gen), "conv_obj": np.stack(conv_obj),
           "ga_seconds": ga_seconds, "rs_seconds": rs_seconds, "n_evals": n_evals}
    for name, r in (("ga", ga), ("start", st), ("rs", rs)):
        for k, v in r.items():
            out[f"{name}_{k}"] = v
    return out


def baseline_arrays(pb, ml_plan, demand_h):
    plans = np.stack([sm.repair(op.level_plan(pb, l), pb) for l in SIMPLE_LEVELS.values()])
    simple = held_out_eval(plans, pb, demand_h)
    ml = held_out_eval(ml_plan[None], pb, demand_h)
    out = {}
    for name, r in (("simple", simple), ("ml", ml)):
        for k, v in r.items():
            out[f"{name}_{k}"] = v
    return out


def save_npz(path, arrays, settings):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp.npz")
    np.savez_compressed(tmp, settings=np.array(json.dumps(settings)), **arrays)
    tmp.replace(path)


# ----------------------------------------------------------------------------
# The "no ML" variant: same GA, demand ranges from a simple weekday baseline
# ----------------------------------------------------------------------------
def baseline_window_frame(window):
    """The window table with the forecaster's quantiles replaced by same-weekday quantiles of the training days."""
    df, masks = feature_table()
    rows = df[df["date"].isin(window["date"].unique())]
    w = window.sort_values(["store_id", "item_id", "date"]).reset_index(drop=True)
    rows = rows[rows["store_id"].isin(w["store_id"].unique()) & rows["item_id"].isin(w["item_id"].unique())]
    same = (rows[["store_id", "item_id"]].astype(str).reset_index(drop=True).equals(
        w[["store_id", "item_id"]].astype(str)) and (rows["date"].values == w["date"].values).all())
    if len(rows) != len(w) or not same:
        raise ValueError("Baseline rows do not line up with the window rows.")
    out = w.copy()
    out[sc.QCOLS] = fc.baseline_weekday_quantiles(df[masks["train"]], rows)
    return out


def run_noml(pb, window_base, params, seed, s, demand_h):
    """The same GA, but start plans, mutation levels and training scenarios all use the baseline's quantiles.

    Constraints, prices, costs and the evaluation scenarios are unchanged, so only the demand model differs.
    """
    q_base = sc.window_cubes(window_base)[4]
    pb_noml = dataclasses.replace(pb, q=q_base)

    def scenario_fn(gen):
        return sc.generate_scenarios(window_base, params, s["scenarios"], seed=seed * 10_000 + gen).demand

    t0 = time.time()
    pop, _, _ = op.optimise(pb_noml, scenario_fn, s["pop"], s["gens"], seed, verbose=False)
    seconds = time.time() - t0
    res = held_out_eval(pop, pb, demand_h)             # judged with the ORIGINAL problem and unseen scenarios
    out = {f"noml_{k}": v for k, v in res.items()}
    out["noml_seconds"] = seconds
    return out


def run_pure(pb, window_base, params, seed, s, demand_h):
    """A plain EA with no forecast help anywhere.

    * start plans: random whole numbers of cases (limits only), no quantile plans;
    * mutation: generic moves only (nudge, rescale a row, move cases between stores), no re-level;
    * scoring scenarios: built from the same-weekday history (the baseline quantiles), not the forecaster;
    * gene upper bounds come from the baseline's q95 too. The truck, depot and budget limits are the same
      constraints every method faces. The final plans are judged on the same unseen scenarios as all methods.
    """
    q_base = sc.window_cubes(window_base)[4]
    upper = np.maximum(1, np.ceil(pb.econ.upper_factor * q_base[..., -1] / pb.econ.case_pack)).astype(int)
    pb_pure = dataclasses.replace(pb, q=q_base, upper=upper)

    def scenario_fn(gen):
        return sc.generate_scenarios(window_base, params, s["scenarios"], seed=seed * 10_000 + gen).demand

    t0 = time.time()
    pop, _, _ = op.optimise(pb_pure, scenario_fn, s["pop"], s["gens"], seed, verbose=False, pure=True)
    seconds = time.time() - t0
    res = held_out_eval(pop, pb, demand_h)
    out = {f"pure_{k}": v for k, v in res.items()}
    out["pure_seconds"] = seconds
    return out


def run_ga2(pb, window, params, seed, s, demand_h):
    """The GA with one change made after seeing the annealing results: it may also order low levels (q10 to q20)."""
    def scenario_fn(gen):
        return sc.generate_scenarios(window, params, s["scenarios"], seed=seed * 10_000 + gen).demand

    t0 = time.time()
    pop, _, _ = op.optimise(pb, scenario_fn, s["pop"], s["gens"], seed, verbose=False, low_levels=True)
    seconds = time.time() - t0
    out = {f"ga2_{k}": v for k, v in held_out_eval(pop, pb, demand_h).items()}
    out["ga2_seconds"] = seconds
    return out


def run_ga3(pb, window, params, seed, s, demand_h, plus=True):
    """The extended GA (plus=True) or the same larger budget with the standard GA operators (plus=False).

    Both use population xpop, xgens generations and xscen fresh scenarios per generation. The second one is the
    control: it separates the effect of the extra budget from the effect of the new operators.
    """
    tag = "ga3" if plus else "ga3p"

    def scenario_fn(gen):
        return sc.generate_scenarios(window, params, s["xscen"], seed=seed * 10_000 + gen).demand

    t0 = time.time()
    pop, _, _ = op.optimise(pb, scenario_fn, s["xpop"], s["xgens"], seed, verbose=False, plus=plus)
    seconds = time.time() - t0
    out = {f"{tag}_{k}": v for k, v in held_out_eval(pop, pb, demand_h).items()}
    out[f"{tag}_seconds"] = seconds
    out[f"{tag}_budget"] = np.array([s["xpop"], s["xgens"], s["xscen"]])
    return out


def run_sa(pb, window, params, seed, s, demand_h, improved=False):
    """Parallel simulated annealing: same starts, moves, scenarios and evaluation budget as one GA run.

    improved=True is the second version, made after seeing that the first one ended below its own starting plans:
    a best-so-far archive is kept and returned, and the temperature is 4 times lower (0.005 down to 0.0001).
    These two changes were made once and not tuned further.
    """
    tag = "sa2" if improved else "sa"
    def scenario_fn(gen):
        return sc.generate_scenarios(window, params, s["scenarios"], seed=seed * 10_000 + gen).demand

    t0 = time.time()
    if improved:
        plans, _ = op.simulated_annealing(pb, scenario_fn, s["pop"], s["gens"], seed, t_start=0.005, t_end=0.0001,
                                          keep_best=True)
    else:
        plans, _ = op.simulated_annealing(pb, scenario_fn, s["pop"], s["gens"], seed)
    seconds = time.time() - t0
    res = held_out_eval(plans, pb, demand_h)
    out = {f"{tag}_{k}": v for k, v in res.items()}
    out[f"{tag}_seconds"] = seconds
    return out


# ----------------------------------------------------------------------------
# Commands: prepare / run
# ----------------------------------------------------------------------------
def window_setup(window_index, settings):
    data = pd.read_csv(fc.DATA_PATH, parse_dates=["date"])
    forecasts = pd.read_csv(fc.FORECAST_PATH, parse_dates=["date"])
    params = sc.load_params()
    start, window = list(sc.plan_windows(forecasts))[window_index]
    pb = sm.build_problem(window, data)
    demand_h = sc.generate_scenarios(window, params, settings["heldout"], seed=HELD_OUT_SEED + window_index).demand
    demand_c = sc.generate_scenarios(window, params, settings["conv_scenarios"], seed=CONV_SEED + window_index).demand
    return start, window, params, pb, demand_h, demand_c


def cmd_prepare(windows, settings, out_dir=OUT_DIR, force=False):
    bundle = load_ml_policy(sm.Economics())
    for w in windows:
        path = out_dir / f"w{w}_base.npz"
        if path.exists() and not force:
            print(f"window {w}: fixed plans already scored")
            continue
        start, window, params, pb, demand_h, _ = window_setup(w, settings)
        arrays = baseline_arrays(pb, ml_policy_plan(pb, bundle), demand_h)
        save_npz(path, arrays, {"heldout": settings["heldout"]})        # these plans do not depend on pop/gens
        print(f"window {w} ({start.date()}): scored the simple plans and the ML policy")


def cmd_run(windows, seeds, settings, out_dir=OUT_DIR, force=False):
    cmd_prepare(windows, settings, out_dir)
    for w in windows:
        start, window, params, pb, demand_h, demand_c = window_setup(w, settings)
        for seed in seeds:
            path = out_dir / f"w{w}_s{seed}.npz"
            if path.exists() and not force:
                print(f"window {w} seed {seed}: done already, skipping")
                continue
            t0 = time.time()
            print(f"window {w} ({start.date()}) seed {seed}: running ...", flush=True)
            arrays = run_methods(pb, window, params, seed, settings, demand_h, demand_c)
            save_npz(path, arrays, settings)
            print(f"  finished in {(time.time() - t0) / 60:.1f} min "
                  f"(GA {arrays['ga_seconds'] / 60:.1f} min, random search {arrays['rs_seconds'] / 60:.1f} min)", flush=True)


def cmd_runnoml(windows, seeds, settings, out_dir=OUT_DIR, force=False):
    for w in windows:
        start, window, params, pb, demand_h, _ = window_setup(w, settings)
        window_base = baseline_window_frame(window)
        for seed in seeds:
            path = out_dir / f"w{w}_s{seed}_noml.npz"
            if path.exists() and not force:
                print(f"window {w} seed {seed}: no-ML run done already, skipping")
                continue
            print(f"window {w} ({start.date()}) seed {seed}: GA without ML ...", flush=True)
            arrays = run_noml(pb, window_base, params, seed, settings, demand_h)
            save_npz(path, arrays, settings)
            print(f"  finished in {arrays['noml_seconds'] / 60:.1f} min", flush=True)


def bias_ratio(actual, available, q50):
    """Real units sold divided by the forecast median, over days the item was available (1.0 = unbiased)."""
    return float(actual[available].sum() / max(q50[available].sum(), 1e-9))


def cmd_runpure(windows, seeds, settings, out_dir=OUT_DIR, force=False):
    for w in windows:
        start, window, params, pb, demand_h, _ = window_setup(w, settings)
        window_base = baseline_window_frame(window)
        for seed in seeds:
            path = out_dir / f"w{w}_s{seed}_pure.npz"
            if path.exists() and not force:
                print(f"window {w} seed {seed}: pure EA done already, skipping")
                continue
            print(f"window {w} ({start.date()}) seed {seed}: running the EA without any forecast ...", flush=True)
            arrays = run_pure(pb, window_base, params, seed, settings, demand_h)
            save_npz(path, arrays, settings)
            print(f"  finished in {arrays['pure_seconds'] / 60:.1f} min", flush=True)


def cmd_runga2(windows, seeds, settings, out_dir=OUT_DIR, force=False):
    for w in windows:
        start, window, params, pb, demand_h, _ = window_setup(w, settings)
        for seed in seeds:
            path = out_dir / f"w{w}_s{seed}_ga2.npz"
            if path.exists() and not force:
                print(f"window {w} seed {seed}: lower-levels GA done already, skipping")
                continue
            print(f"window {w} ({start.date()}) seed {seed}: running the GA with lower levels ...", flush=True)
            arrays = run_ga2(pb, window, params, seed, settings, demand_h)
            save_npz(path, arrays, settings)
            print(f"  finished in {arrays['ga2_seconds'] / 60:.1f} min", flush=True)


def cmd_runga3(windows, seeds, settings, out_dir=OUT_DIR, force=False, plus=True):
    tag, label = ("ga3", "extended GA") if plus else ("ga3p", "longer plain GA")
    saved = {k: v for k, v in settings.items() if k in SETTINGS}        # keep the file settings identical to the rest
    for w in windows:
        start, window, params, pb, demand_h, _ = window_setup(w, settings)
        for seed in seeds:
            path = out_dir / f"w{w}_s{seed}_{tag}.npz"
            if path.exists() and not force:
                print(f"window {w} seed {seed}: {label} done already, skipping")
                continue
            print(f"window {w} ({start.date()}) seed {seed}: running the {label} "
                  f"(pop {settings['xpop']}, {settings['xgens']} generations, {settings['xscen']} scenarios) ...",
                  flush=True)
            arrays = run_ga3(pb, window, params, seed, settings, demand_h, plus=plus)
            save_npz(path, arrays, saved)
            print(f"  finished in {arrays[tag + '_seconds'] / 60:.1f} min", flush=True)


def cmd_runsa(windows, seeds, settings, out_dir=OUT_DIR, force=False, improved=False):
    tag = "sa2" if improved else "sa"
    for w in windows:
        start, window, params, pb, demand_h, _ = window_setup(w, settings)
        for seed in seeds:
            path = out_dir / f"w{w}_s{seed}_{tag}.npz"
            if path.exists() and not force:
                print(f"window {w} seed {seed}: annealing done already, skipping")
                continue
            print(f"window {w} ({start.date()}) seed {seed}: running simulated annealing"
                  f"{' (improved)' if improved else ''} ...", flush=True)
            arrays = run_sa(pb, window, params, seed, settings, demand_h, improved=improved)
            save_npz(path, arrays, settings)
            print(f"  finished in {arrays[tag + '_seconds'] / 60:.1f} min", flush=True)


def noml_check(pb, window_base, demand_h, noml_runs):
    """Is the no-ML GA doing its job? Compare it with the plain order rules from the SAME weekday baseline.

    If the GA beats its own starting rules, the optimiser works and the gap to the ML version is the demand model.
    """
    q_base = sc.window_cubes(window_base)[4]
    pb_base = dataclasses.replace(pb, q=q_base)
    plans = np.stack([sm.repair(op.level_plan(pb_base, l), pb) for l in SIMPLE_LEVELS.values()])
    rules = held_out_eval(plans, pb, demand_h)
    best = int(np.argmin(rules["obj"][:, 0]))
    ga_exp = np.mean([-z["noml_obj"][:, 0].min() for z in noml_runs])
    ga_real = np.mean([z["noml_real_profit"][int(np.argmin(z["noml_obj"][:, 0]))] for z in noml_runs])
    return {"bias_forecaster": bias_ratio(pb.actual, pb.available, pb.q[..., fc.QUANTILES.index(0.50)]),
            "bias_weekday_baseline": bias_ratio(pb.actual, pb.available, q_base[..., fc.QUANTILES.index(0.50)]),
            "baseline_rules_expected_profit": -rules["obj"][best, 0], "ga_no_ml_expected_profit": ga_exp,
            "baseline_rules_real_profit": rules["real_profit"][best], "ga_no_ml_real_profit": ga_real}


def cmd_checknoml(windows, settings, out_dir=OUT_DIR):
    rows = []
    for w in windows:
        files = sorted(Path(out_dir).glob(f"w{w}_s*_noml.npz"))
        if not files:
            print(f"window {w}: no no-ML results found, skipping")
            continue
        start, window, params, pb, demand_h, _ = window_setup(w, settings)
        runs = [dict(np.load(f)) for f in files]
        rows.append(dict(window=w, n_runs=len(runs), **noml_check(pb, baseline_window_frame(window), demand_h, runs)))
    df = pd.DataFrame(rows).set_index("window")
    with pd.option_context("display.width", 220, "display.float_format", "{:,.3f}".format):
        print("\nBias = real units sold / forecast median (1.0 is unbiased; below 1 means the forecast is too high).")
        print("Profit columns compare the weekday baseline's own simple order rules with the GA built on it.\n")
        print(df.T)
    gap = df["ga_no_ml_expected_profit"] - df["baseline_rules_expected_profit"]
    print("\nExpected-profit gain of the no-ML GA over its own baseline order rules, per window:")
    print(gap.round(0).to_string())
    ok = int((gap >= -1e-6).sum())
    print(f"\nThe no-ML GA is at least as good as its own baseline rules in {ok} of {len(df)} windows "
          f"(0 gain would mean the search found nothing beyond its seeded rules).")
    return df


# ----------------------------------------------------------------------------
# Analysis
# ----------------------------------------------------------------------------
def load_results(out_dir=OUT_DIR):
    runs, base, extra, run_settings, held = {}, {}, [], set(), set()
    for f in sorted(Path(out_dir).glob("w*_*.npz")):
        z = dict(np.load(f))
        cfg = json.loads(str(z.pop("settings")))
        held.add(cfg["heldout"])
        name = f.stem
        w = int(name.split("_")[0][1:])
        if name.endswith("_base"):
            base[w] = z
            continue
        run_settings.add(json.dumps(cfg, sort_keys=True))
        seed = int(name.split("_s")[1].split("_")[0])
        if name.endswith(("_noml", "_pure", "_sa", "_sa2", "_ga2", "_ga3", "_ga3p")):
            extra.append(((w, seed), z))
        else:
            runs[(w, seed)] = z
    for key, z in extra:                      # attach the optional no-ML / no-forecast results to their run
        if key in runs:
            runs[key].update(z)
        else:
            print(f"Note: an extra result for window {key[0]} seed {key[1]} has no matching main run; ignored.")
    if len(run_settings) > 1 or len(held) > 1:
        print("WARNING: result files were produced with different settings (mixing them is not a fair comparison):",
              run_settings, "held-out sizes", held)
    return runs, base


def nd_front(F):
    return F[op.non_dominated_sort(F) == 0]


def reference_box(fronts, margin=0.10):
    """Ideal corner and a slightly-worse-than-nadir reference corner of the combined non-dominated set."""
    allf = nd_front(np.concatenate(fronts))
    lo, hi = allf.min(axis=0), allf.max(axis=0)
    span = np.maximum(hi - lo, 1e-9)
    return lo, hi + margin * span


def hv_norm(F, lo, ref, n=200_000, seed=0):
    return op.hypervolume(nd_front(F), lo, ref, n, seed) / float(np.prod(ref - lo))


def method_arrays(runs, base, w, seed, method):
    key = {"GA": "ga", "Starting plans": "start", "Random search": "rs", "Simple plans": "simple", "ML policy": "ml",
           NOML: "noml", PURE: "pure", SA: "sa", SA2: "sa2", GA2: "ga2", GA3: "ga3", GA3P: "ga3p"}[method]
    src = base[w] if method in ("Simple plans", "ML policy") else runs[(w, seed)]
    return src[f"{key}_obj"], src[f"{key}_real_profit"], src[f"{key}_real_waste"]


def dominated_share(F_plans, F_by):
    """Share of plans in F_plans that are dominated by at least one plan of F_by."""
    le = (F_by[:, None, :] <= F_plans[None]).all(axis=2)
    lt = (F_by[:, None, :] < F_plans[None]).any(axis=2)
    return float((le & lt).any(axis=0).mean())


def analyse(out_dir=OUT_DIR, results_dir=Path("results"), hv_samples=200_000):
    runs, base = load_results(out_dir)
    if not runs:
        print("No finished runs found. Run:  python src/experiments.py run")
        return None
    windows = sorted({w for w, _ in runs})
    methods = (METHODS + ([NOML] if any("noml_obj" in z for z in runs.values()) else [])
               + ([PURE] if any("pure_obj" in z for z in runs.values()) else [])
               + ([SA] if any("sa_obj" in z for z in runs.values()) else [])
               + ([SA2] if any("sa2_obj" in z for z in runs.values()) else [])
               + ([GA2] if any("ga2_obj" in z for z in runs.values()) else [])
               + ([GA3] if any("ga3_obj" in z for z in runs.values()) else [])
               + ([GA3P] if any("ga3p_obj" in z for z in runs.values()) else []))
    missing = [w for w in windows if w not in base]
    if missing:
        raise SystemExit(f"Missing fixed-plan results for windows {missing}; run the 'prepare' command.")

    boxes = {}
    for w in windows:
        fronts = [base[w]["simple_obj"], base[w]["ml_obj"]]
        for (ww, s), z in runs.items():
            if ww == w:
                fronts += [z["ga_obj"], z["start_obj"], z["rs_obj"]] + ([z["noml_obj"]] if "noml_obj" in z else []) \
                          + ([z["pure_obj"]] if "pure_obj" in z else []) \
                          + ([z["sa_obj"]] if "sa_obj" in z else []) \
                          + ([z["sa2_obj"]] if "sa2_obj" in z else []) \
                          + ([z["ga2_obj"]] if "ga2_obj" in z else [])
        boxes[w] = reference_box(fronts)      # the extended runs are NOT in this box, so earlier numbers do not move

    rows, dom_rows = [], []
    for (w, s) in sorted(runs):
        lo, ref = boxes[w]
        for m in methods:
            if m == NOML and "noml_obj" not in runs[(w, s)]:
                continue
            if m == PURE and "pure_obj" not in runs[(w, s)]:
                continue
            if m == SA and "sa_obj" not in runs[(w, s)]:
                continue
            if m == SA2 and "sa2_obj" not in runs[(w, s)]:
                continue
            if m == GA2 and "ga2_obj" not in runs[(w, s)]:
                continue
            if m == GA3 and "ga3_obj" not in runs[(w, s)]:
                continue
            if m == GA3P and "ga3p_obj" not in runs[(w, s)]:
                continue
            F, rp, rw = method_arrays(runs, base, w, s, m)
            nd = op.non_dominated_sort(F) == 0
            best = int(np.argmin(F[:, 0]))
            rows.append(dict(window=w, seed=s, method=m, hv=hv_norm(F, lo, ref, hv_samples), n_plans=int(nd.sum()),
                             best_profit=-F[:, 0].min(), lowest_waste=F[:, 1].min(), lowest_cvar_loss=F[:, 2].min(),
                             real_profit_of_best=rp[best], real_waste_of_best=rw[best]))
        ga = nd_front(runs[(w, s)]["ga_obj"])
        dom_rows.append(dict(window=w, seed=s,
                             simple_dominated=dominated_share(base[w]["simple_obj"], ga),
                             ml_dominated=dominated_share(base[w]["ml_obj"], ga),
                             start_dominated=dominated_share(nd_front(runs[(w, s)]["start_obj"]), ga),
                             rs_dominated=dominated_share(nd_front(runs[(w, s)]["rs_obj"]), ga),
                             noml_dominated=(dominated_share(nd_front(runs[(w, s)]["noml_obj"]), ga)
                                             if "noml_obj" in runs[(w, s)] else np.nan),
                             pure_dominated=(dominated_share(nd_front(runs[(w, s)]["pure_obj"]), ga)
                                             if "pure_obj" in runs[(w, s)] else np.nan),
                             sa_dominated=(dominated_share(nd_front(runs[(w, s)]["sa_obj"]), ga)
                                           if "sa_obj" in runs[(w, s)] else np.nan),
                             sa2_dominated=(dominated_share(nd_front(runs[(w, s)]["sa2_obj"]), ga)
                                            if "sa2_obj" in runs[(w, s)] else np.nan),
                             ga2_dominated=(dominated_share(nd_front(runs[(w, s)]["ga2_obj"]), ga)
                                            if "ga2_obj" in runs[(w, s)] else np.nan),
                             ga_dominated_by_ga3=(dominated_share(ga, nd_front(runs[(w, s)]["ga3_obj"]))
                                                  if "ga3_obj" in runs[(w, s)] else np.nan),
                             ga_dominated_by_ga3p=(dominated_share(ga, nd_front(runs[(w, s)]["ga3p_obj"]))
                                                   if "ga3p_obj" in runs[(w, s)] else np.nan)))
    df = pd.DataFrame(rows)
    dom = pd.DataFrame(dom_rows)

    tests = []
    for other in [m for m in methods[1:] if m not in (GA3, GA3P)]:
        piv = (df[df["method"].isin(["GA", other])].pivot_table(index=["window", "seed"], columns="method", values="hv")
               .dropna())
        scopes = [("all windows", piv)] + [(f"window {w}", piv.xs(w, level="window")) for w in windows]
        for label, p in scopes:
            d = (p["GA"] - p[other]).to_numpy()
            try:
                pval = wilcoxon(d, alternative="greater").pvalue if np.any(d != 0) else 1.0
            except ValueError:
                pval = float("nan")
            tests.append(dict(rival=other, scope=label, n_pairs=len(d), ga_wins=int((d > 0).sum()),
                              mean_hv_gap=float(d.mean()), p_value=float(pval)))
    tests = pd.DataFrame(tests)

    # the extended runs are compared the other way round: is the new version better than the standard GA?
    ext = []
    for first, second in ((GA3, "GA"), (GA3P, "GA"), (GA3, GA3P)):
        if first not in methods or second not in methods:
            continue
        piv = (df[df["method"].isin([first, second])].pivot_table(index=["window", "seed"], columns="method",
                                                                    values="hv").dropna())
        if len(piv) == 0:
            continue
        d = (piv[first] - piv[second]).to_numpy()
        try:
            pval = wilcoxon(d, alternative="greater").pvalue if np.any(d != 0) else 1.0
        except ValueError:
            pval = float("nan")
        ext.append(dict(first=first, second=second, n_pairs=len(d), first_wins=int((d > 0).sum()),
                        mean_hv_gap=float(d.mean()), p_value=float(pval)))
    ext = pd.DataFrame(ext)

    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(results_dir / "experiments_summary.csv", index=False)
    tests.to_csv(results_dir / "experiments_tests.csv", index=False)
    if len(ext):
        ext.to_csv(results_dir / "experiments_extended_tests.csv", index=False)
    dom.to_csv(results_dir / "experiments_dominance.csv", index=False)

    summary = df.groupby("method").agg(
        hypervolume=("hv", "mean"), hv_sd=("hv", "std"), plans_on_front=("n_plans", "mean"),
        best_profit=("best_profit", "mean"), lowest_waste=("lowest_waste", "mean"),
        real_profit_of_best=("real_profit_of_best", "mean")).reindex(methods)
    n_runs = len(runs)
    with pd.option_context("display.width", 200, "display.float_format", "{:,.3f}".format):
        print(f"\n{n_runs} finished runs over windows {windows}. Normalised hypervolume (bigger is better) and friends:")
        print(summary)
        print("\nWilcoxon signed-rank, one-sided: is the GA's hypervolume larger than the rival's?")
        print(tests.to_string(index=False))
        if len(ext):
            print("\nExtended runs, one-sided Wilcoxon: is the first method's hypervolume larger than the second's?")
            print(ext.to_string(index=False))
        print("\nShare of the rival's plans that some GA plan dominates (mean over runs):")
        print(dom[["simple_dominated", "ml_dominated", "start_dominated", "rs_dominated", "noml_dominated",
                  "pure_dominated", "sa_dominated", "sa2_dominated", "ga2_dominated", "ga_dominated_by_ga3",
                  "ga_dominated_by_ga3p"]].mean().dropna().to_string())
        print(f"\nGA time per run: {np.mean([z['ga_seconds'] for z in runs.values()]) / 60:.1f} min; "
              f"random search: {np.mean([z['rs_seconds'] for z in runs.values()]) / 60:.1f} min")

    # ---- plots ----
    fig, ax = plt.subplots(figsize=(8, 4.5))
    data = [df[df["method"] == m]["hv"].to_numpy() for m in methods]
    ax.boxplot(data, tick_labels=methods, showmeans=True)
    ax.set_ylabel("normalised hypervolume (higher is better)")
    ax.set_title("Quality of each method's set of plans, all windows and seeds")
    plt.setp(ax.get_xticklabels(), rotation=15)
    fig.tight_layout()
    fig.savefig(results_dir / "experiments_hypervolume.png", dpi=130)
    plt.close(fig)

    fig, axes = plt.subplots(1, len(windows), figsize=(4.6 * len(windows), 4.2), squeeze=False)
    first_seed = {w: min(s for ww, s in runs if ww == w) for w in windows}
    for ax, w in zip(axes[0], windows):
        z, b = runs[(w, first_seed[w])], base[w]
        for key, lab, col in (("rs", "random search", "tab:gray"), ("start", "starting plans", "tab:orange"),
                              ("ga", "GA", "tab:blue")):
            f = nd_front(z[f"{key}_obj"])
            ax.scatter(f[:, 1], -f[:, 0], s=14, color=col, label=lab, alpha=0.8)
        ax.scatter(b["simple_obj"][:, 1], -b["simple_obj"][:, 0], marker="x", color="red", s=50, label="simple plans")
        ax.scatter(b["ml_obj"][:, 1], -b["ml_obj"][:, 0], marker="D", color="green", s=40, label="ML policy")
        ax.set_title(f"window {w}, seed {first_seed[w]}")
        ax.set_xlabel("expected waste cost")
        ax.set_ylabel("expected profit")
    axes[0][0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(results_dir / "experiments_fronts.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.2))
    for w in windows:
        lo, ref = boxes[w]
        curves = []
        for (ww, s), z in runs.items():
            if ww == w:
                curves.append([hv_norm(o, lo, ref, 50_000) for o in z["conv_obj"]])
                gens = z["conv_gen"]
        curves = np.array(curves)
        line, = ax.plot(gens, curves.mean(axis=0), label=f"window {w}")
        ax.fill_between(gens, curves.min(axis=0), curves.max(axis=0), alpha=0.15, color=line.get_color())
    ax.set_xlabel("generation")
    ax.set_ylabel("normalised hypervolume on fixed unseen scenarios")
    ax.set_title("GA convergence (mean and min-max over seeds)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(results_dir / "experiments_convergence.png", dpi=130)
    plt.close(fig)
    print("\nSaved results/experiments_summary.csv, experiments_tests.csv, experiments_dominance.csv "
          "and experiments_hypervolume/fronts/convergence.png")
    return df, tests, dom


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("prepare", "run", "runnoml", "runpure", "runsa", "runsa2", "runga2", "runga3", "runga3p",
                 "checknoml"):
        p = sub.add_parser(name)
        p.add_argument("--windows", type=int, nargs="+", default=[0, 1, 2, 3])
        p.add_argument("--pop", type=int, default=SETTINGS["pop"])
        p.add_argument("--gens", type=int, default=SETTINGS["gens"])
        p.add_argument("--scenarios", type=int, default=SETTINGS["scenarios"])
        p.add_argument("--heldout", type=int, default=SETTINGS["heldout"])
        p.add_argument("--force", action="store_true")
        if name in ("runga3", "runga3p"):
            p.add_argument("--xpop", type=int, default=EXT_DEFAULTS["xpop"])
            p.add_argument("--xgens", type=int, default=EXT_DEFAULTS["xgens"])
            p.add_argument("--xscen", type=int, default=EXT_DEFAULTS["xscen"])
        if name in ("run", "runnoml", "runpure", "runsa", "runsa2", "runga2", "runga3", "runga3p"):
            p.add_argument("--seeds", type=int, nargs="+",
                           default=[0, 1] if name != "run" and name != "runnoml" else [0, 1, 2, 3, 4])
    sub.add_parser("analyse")
    a = parser.parse_args()
    if a.cmd == "analyse":
        analyse()
    else:
        s = dict(SETTINGS, pop=a.pop, gens=a.gens, scenarios=a.scenarios, heldout=a.heldout)
        if a.cmd == "prepare":
            cmd_prepare(a.windows, s, force=a.force)
        elif a.cmd == "runnoml":
            cmd_runnoml(a.windows, a.seeds, s, force=a.force)
        elif a.cmd == "runpure":
            cmd_runpure(a.windows, a.seeds, s, force=a.force)
        elif a.cmd == "runsa":
            cmd_runsa(a.windows, a.seeds, s, force=a.force)
        elif a.cmd == "runga2":
            cmd_runga2(a.windows, a.seeds, s, force=a.force)
        elif a.cmd in ("runga3", "runga3p"):
            s.update(xpop=a.xpop, xgens=a.xgens, xscen=a.xscen)
            cmd_runga3(a.windows, a.seeds, s, force=a.force, plus=(a.cmd == "runga3"))
        elif a.cmd == "runsa2":
            cmd_runsa(a.windows, a.seeds, s, force=a.force, improved=True)
        elif a.cmd == "checknoml":
            cmd_checknoml(a.windows, s)
        else:
            cmd_run(a.windows, a.seeds, s, force=a.force)