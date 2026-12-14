"""M3 - Scenario generator.

Turns the forecaster's seven quantiles for every store x item x day into many
imagined futures ("scenarios") of demand for a 14-day planning window.

How it works
------------
1. Marginal distribution of each cell. The seven quantiles (plus the fact that
   demand cannot be negative) define a quantile function: straight lines between
   the knots, and an exponential tail above the 95% quantile. Feeding a uniform
   random number u through it gives one random demand value.
2. Dependence between cells. If every cell used its own independent u, good and
   bad days would average out and plans would look safer than they are. So the
   normal scores z = Phi^-1(u) are built from shared shocks (a Gaussian copula):

       z = a*G[day] + b*S[store, day] + c*I[item, day] + sqrt(1-a^2-b^2-c^2)*noise

   G: chain-wide shock, S: store-wide shock, I: item-wide shock. Each shock
   (and each cell's own noise) follows an AR(1) pattern over the days, so a slow
   week stays slow and a cell that runs high tends to keep running high.
3. The strengths a, b, c and the day-to-day persistence phi are ESTIMATED from
   how the forecaster's errors co-moved in the validation period (never the
   test period), not guessed.

Run from the project root (after data_prep.py and forecaster.py):
    python src/scenarios.py
"""
import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import ndtr, ndtri

import forecaster as fc

QUANTILES = fc.QUANTILES
QCOLS = [fc.qname(q) for q in QUANTILES]
PROBS = np.array([0.0] + list(QUANTILES))   # knot probabilities; p=0 is anchored at 0 units
HORIZON = 14                                # planning window length in days
MAX_U = 0.999                               # cap on the sampled probability (limits extreme tails)
PARAMS_PATH = Path("models/scenario_params.json")
RESULTS_DIR = Path("results")


# ----------------------------------------------------------------------------
# Marginal distribution from the seven quantiles
# ----------------------------------------------------------------------------
def make_knots(q_values):
    """(..., 7) quantile values -> (..., 8) knots with a 0-unit anchor at p = 0."""
    q_values = np.asarray(q_values, dtype=float)
    return np.concatenate([np.zeros(q_values.shape[:-1] + (1,)), q_values], axis=-1)


def _tail_scale(V):
    """Scale of the exponential upper tail, chosen so the tail passes through the 90% and 95% knots."""
    gap = V[..., 7] - V[..., 6]
    floor = np.maximum(0.05 * V[..., 7], 0.2)          # keeps the tail from collapsing when q90 == q95
    return np.maximum(gap / np.log(2.0), floor)


def quantile_fn(u, V):
    """Inverse CDF. u: probabilities in (0, 1); V: knots broadcastable to u.shape + (8,)."""
    u = np.minimum(np.asarray(u, dtype=float), MAX_U)
    V = np.broadcast_to(V, u.shape + (8,))
    k = np.clip(np.searchsorted(PROBS, u, side="right") - 1, 0, 6)
    v0 = np.take_along_axis(V, k[..., None], axis=-1)[..., 0]
    v1 = np.take_along_axis(V, (k + 1)[..., None], axis=-1)[..., 0]
    p0, p1 = PROBS[k], PROBS[k + 1]
    inside = v0 + (u - p0) / (p1 - p0) * (v1 - v0)
    tail = V[..., 7] + _tail_scale(V) * np.log(0.05 / (1.0 - u))
    return np.where(u > 0.95, tail, inside)


def cdf_fn(x, V):
    """P(X <= x) for the same distribution. x: (n,), V: (n, 8)."""
    x = np.asarray(x, dtype=float)
    j = (x[..., None] >= V).sum(axis=-1) - 1             # last knot at or below x (-1 if x < 0)
    jc = np.clip(j, 0, 6)
    v0 = np.take_along_axis(V, jc[..., None], axis=-1)[..., 0]
    v1 = np.take_along_axis(V, (jc + 1)[..., None], axis=-1)[..., 0]
    p0, p1 = PROBS[jc], PROBS[jc + 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        frac = np.where(v1 > v0, (x - v0) / (v1 - v0), 0.0)
    inside = p0 + frac * (p1 - p0)
    tail = 1.0 - 0.05 * np.exp(-(x - V[..., 7]) / _tail_scale(V))
    out = np.where(j >= 7, tail, inside)
    return np.where(j < 0, 0.0, out)


def randomized_pit(y, V, rng):
    """Probability-integral transform of integer outcomes, randomised within each integer's mass."""
    lo, hi = cdf_fn(y - 0.5, V), cdf_fn(y + 0.5, V)
    u = lo + rng.random(len(y)) * (hi - lo)
    return np.clip(u, 1e-4, 1 - 1e-4)


# ----------------------------------------------------------------------------
# Dependence: estimate the shock strengths from the validation period
# ----------------------------------------------------------------------------
def _pair_sums(a):
    """Sums of a_x * a_y over ordered pairs of distinct cells on the same day.

    a: (days, stores, items). Returns (all pairs, same-store pairs, same-item pairs), each (days,).
    """
    total = a.sum(axis=(1, 2)) ** 2 - (a ** 2).sum(axis=(1, 2))
    same_store = (a.sum(axis=2) ** 2 - (a ** 2).sum(axis=2)).sum(axis=1)
    same_item = (a.sum(axis=1) ** 2 - (a ** 2).sum(axis=1)).sum(axis=1)
    return total, same_store, same_item


def fit_dependence(Z):
    """Estimate shock strengths from a cube of normal scores Z (days, stores, items); NaN = missing."""
    m = ~np.isnan(Z)
    z = np.where(m, Z, 0.0)
    mf = m.astype(float)
    zt, zs, zi = _pair_sums(z)
    ct, cs, ci = _pair_sums(mf)
    var = (z ** 2).sum() / mf.sum()

    rho_chain = (zt - zs - zi).sum() / (ct - cs - ci).sum() / var     # different store AND item
    rho_store = zs.sum() / cs.sum() / var                             # same store, different item
    rho_item = zi.sum() / ci.sum() / var                              # same item, different store
    both = m[1:] & m[:-1]
    rho_lag1 = (z[1:] * z[:-1])[both].sum() / both.sum() / var        # same cell, consecutive days

    a2 = max(rho_chain, 0.0)
    b2 = max(rho_store - rho_chain, 0.0)
    c2 = max(rho_item - rho_chain, 0.0)
    total = a2 + b2 + c2
    if total > 0.9:                                                   # keep some idiosyncratic noise
        a2, b2, c2, total = (v * 0.9 / total for v in (a2, b2, c2, total))
    # Two persistence values.
    #  phi       (shared shocks): day-to-day correlation of the chain-wide AVERAGE surprise. Averaging over
    #            hundreds of cells removes almost all of each cell's own noise, leaving the shared part.
    #  phi_noise (each cell's own noise): what remains of the single-cell day-to-day correlation once the
    #            shared part is accounted for:  rho_lag1 = total * phi + (1 - total) * phi_noise.
    day_mean = z.sum(axis=(1, 2)) / np.maximum(mf.sum(axis=(1, 2)), 1.0)
    r_mean = float(np.corrcoef(day_mean[1:], day_mean[:-1])[0, 1]) if len(day_mean) > 4 else 0.0
    phi = float(np.clip(r_mean if np.isfinite(r_mean) else 0.0, 0.0, 0.9))
    phi_noise = float(np.clip((rho_lag1 - total * phi) / (1.0 - total), 0.0, 0.9))
    return {
        "a": round(float(np.sqrt(a2)), 4), "b": round(float(np.sqrt(b2)), 4),
        "c": round(float(np.sqrt(c2)), 4), "phi": round(phi, 4), "phi_noise": round(phi_noise, 4),
        "rho_chain": round(float(rho_chain), 4), "rho_store": round(float(rho_store), 4),
        "rho_item": round(float(rho_item), 4), "rho_lag1": round(float(rho_lag1), 4),
        "score_variance": round(float(var), 4), "n_days": int(Z.shape[0]),
    }


def fit_dependence_from_frame(frame, seed=0):
    """frame: store_id, item_id, date, units, unavailable and the seven quantile columns."""
    frame = frame[frame["unavailable"] == 0]
    V = make_knots(frame[QCOLS].to_numpy(float))
    u = randomized_pit(frame["units"].to_numpy(float), V, np.random.default_rng(seed))
    z = ndtri(u)
    d = pd.factorize(frame["date"], sort=True)[0]
    s = pd.factorize(frame["store_id"], sort=True)[0]
    i = pd.factorize(frame["item_id"], sort=True)[0]
    Z = np.full((d.max() + 1, s.max() + 1, i.max() + 1), np.nan)
    Z[d, s, i] = z
    return fit_dependence(Z)


def validation_forecasts(data_path=fc.DATA_PATH, model_path=fc.MODEL_DIR / "quantile_models.joblib"):
    """Out-of-sample forecasts for the validation days, from the saved models."""
    bundle = joblib.load(model_path)
    df = fc.load_data(data_path)
    masks, info = fc.split_masks(df)
    df = fc.build_features(df, price_ref_end=info["valid_start"] - pd.Timedelta(days=1))
    valid = df[masks["valid"]]
    P = fc.predict_quantiles(bundle["models"], bundle["best_rounds"], valid)
    out = valid[fc.KEYS + ["date", "units", "unavailable"]].copy()
    for j, q in enumerate(QUANTILES):
        out[fc.qname(q)] = P[:, j]
    return out


# ----------------------------------------------------------------------------
# Generating scenarios
# ----------------------------------------------------------------------------
@dataclass
class Scenarios:
    demand: np.ndarray      # (n_scenarios, stores, items, days), non-negative integers
    stores: list
    items: list
    dates: list


def _ar1(rng, prefix, n_days, phi):
    """Unit-variance AR(1) processes along the last axis, shape prefix + (n_days,)."""
    x = np.empty(tuple(prefix) + (n_days,))
    x[..., 0] = rng.standard_normal(prefix)
    scale = np.sqrt(1.0 - phi ** 2)
    for d in range(1, n_days):
        x[..., d] = phi * x[..., d - 1] + scale * rng.standard_normal(prefix)
    return x


def window_cubes(window):
    """Sort a complete store x item x day window and return its labels and quantile cube."""
    w = window.sort_values(["store_id", "item_id", "date"])
    stores, items, dates = sorted(w["store_id"].unique()), sorted(w["item_id"].unique()), sorted(w["date"].unique())
    ns, ni, nd = len(stores), len(items), len(dates)
    if len(w) != ns * ni * nd:
        raise ValueError("The window must contain every store x item x day exactly once.")
    q = w[QCOLS].to_numpy(float).reshape(ns, ni, nd, len(QCOLS))
    return w, stores, items, dates, q


def generate_scenarios(window, params, n_scenarios=200, seed=0, independent=False):
    """Sample n_scenarios joint demand paths for one planning window.

    independent=True switches the shared shocks off (used only to show why they matter).
    """
    w, stores, items, dates, q = window_cubes(window)
    ns, ni, nd = len(stores), len(items), len(dates)
    rng = np.random.default_rng(seed)
    a, b, c = (0.0, 0.0, 0.0) if independent else (params["a"], params["b"], params["c"])
    phi = params["phi"]

    G = _ar1(rng, (n_scenarios,), nd, phi)               # chain-wide, per day
    S = _ar1(rng, (n_scenarios, ns), nd, phi)            # per store, per day
    I = _ar1(rng, (n_scenarios, ni), nd, phi)            # per item, per day
    E = _ar1(rng, (n_scenarios, ns, ni), nd, params.get("phi_noise", phi))   # cell-specific noise
    z = (a * G[:, None, None, :] + b * S[:, :, None, :] + c * I[:, None, :, :]
         + np.sqrt(1.0 - a * a - b * b - c * c) * E)

    demand = np.rint(quantile_fn(ndtr(z), make_knots(q))).astype(np.int32)
    return Scenarios(np.maximum(demand, 0), stores, items, dates)


def plan_windows(forecasts, days=HORIZON):
    """Split a forecast table into consecutive complete planning windows of `days` days."""
    dates = sorted(forecasts["date"].unique())
    for k in range(len(dates) // days):
        chunk = dates[k * days:(k + 1) * days]
        yield chunk[0], forecasts[forecasts["date"].isin(chunk)]


# ----------------------------------------------------------------------------
# Diagnostics: do the scenarios look like reality?
# ----------------------------------------------------------------------------
def diagnose(forecasts, params, n_scenarios=200, seed=0, results_dir=RESULTS_DIR):
    forecasts = forecasts.copy()
    forecasts["date"] = pd.to_datetime(forecasts["date"])
    cover = {"correlated": {"chain": [], "store": []}, "independent": {"chain": [], "store": []}}
    spread, marg, dates_all, actual_all, band = [], [], [], [], {"correlated": [], "independent": []}

    for k, (start, win) in enumerate(plan_windows(forecasts)):
        w, stores, items, dates, q = window_cubes(win)
        ns, ni, nd = len(stores), len(items), len(dates)
        Y = w["units"].to_numpy(float).reshape(ns, ni, nd)
        M = (w["unavailable"] == 0).to_numpy().reshape(ns, ni, nd)
        actual_chain = (Y * M).sum(axis=(0, 1))
        actual_store = (Y * M).sum(axis=1)
        totals = {}
        for name, indep in (("correlated", False), ("independent", True)):
            sc = generate_scenarios(win, params, n_scenarios, seed + k, independent=indep)
            D = sc.demand * M
            chain = D.sum(axis=(1, 2))                                   # (N, days)
            store = D.sum(axis=2)                                        # (N, stores, days)
            lo, hi = np.percentile(chain, [10, 90], axis=0)
            cover[name]["chain"] += list((actual_chain >= lo) & (actual_chain <= hi))
            slo, shi = np.percentile(store, [10, 90], axis=0)
            cover[name]["store"] += list(((actual_store >= slo) & (actual_store <= shi)).ravel())
            band[name].append((lo, hi))
            totals[name] = chain.sum(axis=1)
            if not indep:
                knots = make_knots(q).reshape(-1, 8)
                for level, j in ((0.10, 1), (0.50, 3), (0.90, 5)):       # columns q10, q50, q90
                    cutoff = np.rint(q[..., j])
                    observed = float((sc.demand <= cutoff[None]).mean())
                    expected = float(cdf_fn(cutoff.ravel() + 0.5, knots).mean())   # what whole-unit rounding implies
                    marg.append((level, observed, expected))
        spread.append((float(totals["correlated"].std()), float(totals["independent"].std()),
                       float((totals["correlated"] < (Y * M).sum()).mean())))
        dates_all += list(dates)
        actual_all += list(actual_chain)

    n_win = len(spread)
    print(f"\nDiagnostics on {n_win} planning windows of {HORIZON} days ({n_scenarios} scenarios each)")
    print("Share of actual values that fall inside the scenarios' 10-90% band (target 0.80):")
    for lvl, label in (("chain", "chain-wide daily demand"), ("store", "store-level daily demand")):
        print(f"  {label:<26} correlated: {np.mean(cover['correlated'][lvl]):.2f}"
              f"   independent: {np.mean(cover['independent'][lvl]):.2f}   (n={len(cover['correlated'][lvl])})")
    sd_c, sd_i = np.mean([s[0] for s in spread]), np.mean([s[1] for s in spread])
    print(f"Spread (std) of 14-day chain-wide demand across scenarios: correlated {sd_c:,.0f}"
          f" vs independent {sd_i:,.0f}  ->  independent draws understate the risk by {sd_c / sd_i:.1f}x")
    print("Where the real 14-day chain-wide total sits among the scenarios (0 = lowest, 1 = highest):",
          ", ".join(f"{s[2]:.2f}" for s in spread))
    mdf = pd.DataFrame(marg, columns=["quantile", "observed", "expected"]).groupby("quantile").mean()
    print("Marginals preserved? share of scenario draws at or below the (rounded) forecast quantile,")
    print("observed vs expected from the forecast distribution (should match; both sit a little above the")
    print("nominal level because demand is rounded to whole units):")
    for level, row in mdf.iterrows():
        print(f"  q{int(level * 100):02d}: observed {row['observed']:.3f}   expected {row['expected']:.3f}")

    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 3.8))
    x = pd.to_datetime(dates_all)
    lo_c = np.concatenate([b[0] for b in band["correlated"]]); hi_c = np.concatenate([b[1] for b in band["correlated"]])
    lo_i = np.concatenate([b[0] for b in band["independent"]]); hi_i = np.concatenate([b[1] for b in band["independent"]])
    ax.fill_between(x, lo_c, hi_c, alpha=0.3, label="scenarios 10-90% (with shared shocks)")
    ax.plot(x, lo_i, "k:", lw=1, label="independent draws 10-90%")
    ax.plot(x, hi_i, "k:", lw=1)
    ax.plot(x, actual_all, "r.", ms=5, label="actual")
    ax.set_title("Chain-wide daily demand: scenarios vs actual (test period)")
    ax.legend(fontsize=8, ncol=3, loc="lower center")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(results_dir / "scenario_diagnostics.png", dpi=150)
    plt.close(fig)
    return {"cover": {n: {k: float(np.mean(v)) for k, v in d.items()} for n, d in cover.items()},
            "std_ratio": float(sd_c / sd_i)}


def load_params(path=PARAMS_PATH):
    with open(path) as f:
        return json.load(f)


def main(n_scenarios=200, seed=42):
    print("Fitting the shock strengths on the validation period ...")
    params = fit_dependence_from_frame(validation_forecasts(), seed=seed)
    PARAMS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(PARAMS_PATH, "w") as f:
        json.dump(params, f, indent=2)
    print(json.dumps(params, indent=2))
    print(f"  shock weights: chain-wide a={params['a']}, store b={params['b']}, item c={params['c']}; "
          f"day-to-day persistence: shared shocks phi={params['phi']}, each cell's own noise phi_noise={params['phi_noise']}")
    test = pd.read_csv(fc.FORECAST_PATH, parse_dates=["date"])
    diagnose(test, params, n_scenarios, seed)
    print(f"\nSaved {PARAMS_PATH} and {RESULTS_DIR / 'scenario_diagnostics.png'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenarios", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    main(n_scenarios=args.scenarios, seed=args.seed)