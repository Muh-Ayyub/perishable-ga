"""M2 - Probabilistic demand forecaster for the M5 subset.

For every store x item x day it predicts a set of demand QUANTILES
(5%, 10%, 25%, 50%, 75%, 90%, 95%), using histogram gradient boosting
(scikit-learn) with one model per quantile.

Design points (worth knowing for the report and the viva)
---------------------------------------------------------
* Horizon-safe features. Every feature built from past sales uses data that is
  at least MIN_LAG = 14 days older than the day being predicted. A plan made on
  day T can therefore forecast days T+1 ... T+14 using only what is known on T.
* Days flagged `unavailable` are not demand. They are excluded from the
  training targets and treated as MISSING (NaN) inside lag / rolling features,
  so fake zeros never leak into the features either.
* Time-based split (never shuffled): train -> validation -> test, in order.
* Baselines: empirical weekday quantiles per series, and "same weekday over
  the last 4 weeks" for point accuracy.

Run from the project root:
    python src/forecaster.py            # full run
    python src/forecaster.py --rounds 60   # quick smoke test
"""
import argparse
import json
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

DATA_PATH = Path("data/processed/m5_subset.csv")
FORECAST_PATH = Path("data/processed/forecasts_test.csv")
MODEL_DIR = Path("models")
RESULTS_DIR = Path("results")

QUANTILES = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
KEYS = ["store_id", "item_id"]

MIN_LAG = 14          # all past-sales features are at least this many days old
LAGS = [14, 21, 28, 35, 42]
WARMUP_DAYS = 42      # first days of each series have no history for the lags
VALID_DAYS = 28       # used to choose the number of boosting rounds
TEST_DAYS = 56        # final 8 weeks, never used for training or tuning
MAX_ROUNDS = 600
SEED = 42

CAT_FEATURES = ["store_id", "item_id", "dept_id", "event_type_1"]
NUM_FEATURES = [
    "dow", "month", "dom", "is_event", "snap",
    "sell_price", "price_rel", "price_chg_7",
    "lag_14", "lag_21", "lag_28", "lag_35", "lag_42",
    "mean_7", "mean_28", "std_28", "zero_share_28", "wd_mean_4",
]
FEATURES = CAT_FEATURES + NUM_FEATURES


def qname(q):
    return f"q{int(round(q * 100)):02d}"


# ----------------------------------------------------------------------------
# Data and features
# ----------------------------------------------------------------------------
def load_data(path=DATA_PATH):
    df = pd.read_csv(path, parse_dates=["date"])
    df = df.sort_values(KEYS + ["date"]).reset_index(drop=True)
    gaps = df.groupby(KEYS)["date"].diff().dt.days.dropna()
    if not (gaps == 1).all():
        raise ValueError("Every series must have consecutive daily rows (lags rely on it).")
    return df


def build_features(df, price_ref_end):
    """Return df with the model features added.

    price_ref_end: prices up to this date are used to compute each series'
    median price (so the price level reference never looks into the test period).
    """
    df = df.copy()

    # --- price features (prices are known in advance, so using the target day's price is fine)
    ref = df[df["date"] <= price_ref_end].groupby(KEYS)["sell_price"].median().rename("price_med")
    df = df.merge(ref, on=KEYS, how="left")
    df["price_rel"] = df["sell_price"] / df["price_med"]
    df["price_chg_7"] = df["sell_price"] / df.groupby(KEYS, sort=False)["sell_price"].shift(7) - 1

    # --- demand history, with unavailable days treated as missing
    df["units_clean"] = df["units"].where(df["unavailable"] == 0)
    gc = df.groupby(KEYS, sort=False)["units_clean"]
    for k in LAGS:
        df[f"lag_{k}"] = gc.shift(k)

    df["_base"] = gc.shift(MIN_LAG)            # what was known MIN_LAG days earlier
    gb = df.groupby(KEYS, sort=False)["_base"]
    df["mean_7"] = gb.transform(lambda s: s.rolling(7, min_periods=3).mean())
    df["mean_28"] = gb.transform(lambda s: s.rolling(28, min_periods=7).mean())
    df["std_28"] = gb.transform(lambda s: s.rolling(28, min_periods=7).std())
    zero = (df["_base"] == 0).astype(float).where(df["_base"].notna())
    df["_zero"] = zero
    df["zero_share_28"] = df.groupby(KEYS, sort=False)["_zero"].transform(
        lambda s: s.rolling(28, min_periods=7).mean())
    df["wd_mean_4"] = df[["lag_14", "lag_21", "lag_28", "lag_35"]].mean(axis=1)

    # --- calendar
    df["dow"] = df["wday"]
    df["dom"] = df["date"].dt.day
    df["is_event"] = (df["event_type_1"] != "none").astype(int)

    for c in CAT_FEATURES:
        df[c] = df[c].astype("category")
    return df.drop(columns=["_base", "_zero", "price_med"])


def split_masks(df, valid_days=VALID_DAYS, test_days=TEST_DAYS):
    last = df["date"].max()
    test_start = last - pd.Timedelta(days=test_days - 1)
    valid_start = test_start - pd.Timedelta(days=valid_days)
    first_ok = df["date"].min() + pd.Timedelta(days=WARMUP_DAYS)
    available = df["unavailable"] == 0
    masks = {
        "train": (df["date"] >= first_ok) & (df["date"] < valid_start) & available,
        "valid": (df["date"] >= valid_start) & (df["date"] < test_start) & available,
        "test": df["date"] >= test_start,          # includes unavailable rows; metrics skip them
    }
    info = {"first_train_day": first_ok, "valid_start": valid_start, "test_start": test_start, "last_day": last}
    return masks, info


# ----------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------
def pinball(y, p, q):
    d = np.asarray(y) - np.asarray(p)
    return float(np.mean(np.maximum(q * d, (q - 1) * d)))


def train_quantile_models(train, valid, max_rounds):
    models, best_rounds = {}, {}
    for q in QUANTILES:
        t0 = time.time()
        model = HistGradientBoostingRegressor(
            loss="quantile", quantile=q,
            learning_rate=0.05, max_iter=max_rounds, max_leaf_nodes=63,
            min_samples_leaf=100, l2_regularization=1.0,
            categorical_features="from_dtype", early_stopping=False,
            random_state=SEED,
        )
        model.fit(train[FEATURES], train["units"])
        # pick the number of rounds that is best on the (later) validation period
        scores = [pinball(valid["units"].values, p, q)
                  for p in model.staged_predict(valid[FEATURES])]
        best = int(np.argmin(scores)) + 1
        models[q], best_rounds[q] = model, best
        print(f"  quantile {q:.2f}: best rounds {best:>4} / {max_rounds}, "
              f"validation pinball {min(scores):.4f}  ({time.time() - t0:.0f}s)")
    return models, best_rounds


def _predict_at(model, X, n_rounds):
    for i, p in enumerate(model.staged_predict(X), start=1):
        if i == n_rounds:
            return p


def predict_quantiles(models, best_rounds, X):
    """Quantile predictions, shape (n_rows, n_quantiles); never crossing, never negative."""
    P = np.column_stack([_predict_at(models[q], X[FEATURES], best_rounds[q]) for q in QUANTILES])
    return np.clip(np.sort(P, axis=1), 0, None)


# ----------------------------------------------------------------------------
# Baselines and evaluation
# ----------------------------------------------------------------------------
def baseline_weekday_quantiles(train, test):
    """Empirical quantiles of each series' sales on the same weekday, from training days."""
    keys = KEYS + ["dow"]
    tr = train[keys].astype(str).assign(units=train["units"].values)
    te = test[keys].astype(str)
    P = np.zeros((len(test), len(QUANTILES)))
    grp = tr.groupby(keys)["units"]
    for j, q in enumerate(QUANTILES):
        table = grp.quantile(q).rename("v").reset_index()
        P[:, j] = te.merge(table, on=keys, how="left")["v"].fillna(0).values
    return P


def evaluate(y, P):
    y = np.asarray(y, dtype=float)
    idx = {q: j for j, q in enumerate(QUANTILES)}
    out = {"pinball_mean": float(np.mean([pinball(y, P[:, j], q) for q, j in idx.items()]))}
    for lo, hi, name in [(0.25, 0.75, "coverage_50"), (0.10, 0.90, "coverage_80"), (0.05, 0.95, "coverage_90")]:
        out[name] = float(np.mean((y >= P[:, idx[lo]]) & (y <= P[:, idx[hi]])))
    out["mae_median"] = float(np.mean(np.abs(y - P[:, idx[0.50]])))
    for q, j in idx.items():
        out[f"hit_{qname(q)}"] = float(np.mean(y <= P[:, j]))   # share of actuals at or below the quantile
    return out


# ----------------------------------------------------------------------------
# Plots
# ----------------------------------------------------------------------------
def plot_calibration(metrics, path):
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect")
    for name, m in metrics.items():
        ax.plot(QUANTILES, [m[f"hit_{qname(q)}"] for q in QUANTILES], "o-", label=name)
    ax.set_xlabel("nominal quantile")
    ax.set_ylabel("share of actuals at or below it")
    ax.set_title("Calibration on the test period")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_example(test_df, P, path):
    d = test_df.assign(**{qname(q): P[:, j] for j, q in enumerate(QUANTILES)})
    d = d[d["unavailable"] == 0]
    series = d.groupby(KEYS, observed=True)["units"].mean().idxmax()
    s = d[(d["store_id"] == series[0]) & (d["item_id"] == series[1])]
    fig, ax = plt.subplots(figsize=(9, 3.5))
    ax.fill_between(s["date"], s["q05"], s["q95"], alpha=0.2, label="5-95%")
    ax.fill_between(s["date"], s["q10"], s["q90"], alpha=0.3, label="10-90%")
    ax.plot(s["date"], s["q50"], lw=1.5, label="median forecast")
    ax.plot(s["date"], s["units"], "k.", ms=4, label="actual")
    ax.set_title(f"Forecast fan, {series[0]} / {series[1]} (test period)")
    ax.legend(fontsize=8, ncol=4)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main(max_rounds=MAX_ROUNDS, valid_days=VALID_DAYS, test_days=TEST_DAYS,
         data_path=DATA_PATH, forecast_path=FORECAST_PATH, model_dir=MODEL_DIR, results_dir=RESULTS_DIR):
    data_path, forecast_path = Path(data_path), Path(forecast_path)
    model_dir, results_dir = Path(model_dir), Path(results_dir)
    for d in (model_dir, results_dir, forecast_path.parent):
        d.mkdir(parents=True, exist_ok=True)

    df = load_data(data_path)
    masks, info = split_masks(df, valid_days, test_days)
    df = build_features(df, price_ref_end=info["valid_start"] - pd.Timedelta(days=1))

    train, valid, test = df[masks["train"]], df[masks["valid"]], df[masks["test"]]
    print(f"Train: {info['first_train_day'].date()} to {(info['valid_start'] - pd.Timedelta(days=1)).date()}"
          f"  ({len(train):,} rows)")
    print(f"Valid: {info['valid_start'].date()} to {(info['test_start'] - pd.Timedelta(days=1)).date()}"
          f"  ({len(valid):,} rows)")
    print(f"Test : {info['test_start'].date()} to {info['last_day'].date()}  ({len(test):,} rows, "
          f"{int((test['unavailable'] == 0).sum()):,} available)")

    print("\nTraining quantile models ...")
    models, best_rounds = train_quantile_models(train, valid, max_rounds)

    P = predict_quantiles(models, best_rounds, test)
    P_base = baseline_weekday_quantiles(train, test)

    ok = (test["unavailable"] == 0).values            # evaluate on available days only
    y = test["units"].values
    point_base = test["wd_mean_4"].fillna(test["mean_28"]).fillna(0).values

    metrics = {
        "Gradient boosting (quantile)": evaluate(y[ok], P[ok]),
        "Weekday empirical quantiles": evaluate(y[ok], P_base[ok]),
    }
    naive_mae = float(np.mean(np.abs(y[ok] - point_base[ok])))

    table = pd.DataFrame(metrics).T
    print("\nTest-period results (available days only; lower pinball/MAE is better):")
    show = table[["pinball_mean", "mae_median", "coverage_50", "coverage_80", "coverage_90"]]
    print(show.round(3).to_string())
    print(f"  'same weekday, last 4 weeks' point forecast MAE: {naive_mae:.3f}")
    print("  Coverage targets: 0.50 / 0.80 / 0.90 (counts with many zeros tend to land at or above target)")

    # save everything the next steps need
    table.assign(naive_point_mae=naive_mae).to_csv(results_dir / "forecast_metrics.csv")
    plot_calibration(metrics, results_dir / "forecast_calibration.png")
    plot_example(test, P, results_dir / "forecast_example.png")
    joblib.dump({"models": models, "best_rounds": best_rounds, "features": FEATURES,
                 "quantiles": QUANTILES}, model_dir / "quantile_models.joblib")
    out = test[KEYS + ["date", "units", "unavailable"]].copy()
    for j, q in enumerate(QUANTILES):
        out[qname(q)] = P[:, j]
    out.to_csv(forecast_path, index=False)
    with open(results_dir / "forecast_split.json", "w") as f:
        json.dump({k: str(v.date()) for k, v in info.items()} | {"best_rounds": {str(q): r for q, r in best_rounds.items()}},
                  f, indent=2)
    print(f"\nSaved forecasts for the test period to {forecast_path}")
    print(f"Saved models to {model_dir / 'quantile_models.joblib'}; plots and metrics to {results_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=MAX_ROUNDS, help="max boosting rounds per quantile")
    parser.add_argument("--valid-days", type=int, default=VALID_DAYS)
    parser.add_argument("--test-days", type=int, default=TEST_DAYS)
    args = parser.parse_args()
    main(max_rounds=args.rounds, valid_days=args.valid_days, test_days=args.test_days)