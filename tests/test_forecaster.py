"""Checks for src/forecaster.py. Self-contained: builds its own small fake data.

Run from the project root:
    python tests/test_forecaster.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import forecaster as fc  # noqa: E402


def make_df(n_days=120, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2015-01-01", periods=n_days)
    parts = []
    for store in ["CA_1", "TX_1"]:
        for item in ["FOODS_3_001", "FOODS_3_002"]:
            parts.append(pd.DataFrame({
                "store_id": store, "item_id": item, "dept_id": "FOODS_3", "state_id": store[:2],
                "date": dates, "units": rng.poisson(6, n_days),
                "wday": dates.dayofweek + 1, "month": dates.month,
                "event_type_1": "none", "snap": rng.integers(0, 2, n_days),
                "sell_price": 2.0 + 0.5 * rng.integers(0, 2, n_days), "unavailable": 0,
            }))
    return pd.concat(parts).sort_values(fc.KEYS + ["date"]).reset_index(drop=True)


def test_pinball_known_values():
    assert abs(fc.pinball([10], [8], 0.9) - 1.8) < 1e-9     # under-forecast costs q * error
    assert abs(fc.pinball([8], [10], 0.9) - 0.2) < 1e-9     # over-forecast costs (1-q) * error


def test_no_future_leakage():
    """Changing sales AFTER day D must not change any feature for days up to D + MIN_LAG."""
    df = make_df()
    ref_end = df["date"].min() + pd.Timedelta(days=60)
    base = fc.build_features(df, ref_end)

    cut = df["date"].min() + pd.Timedelta(days=70)
    changed = df.copy()
    later = changed["date"] > cut
    changed.loc[later, "units"] = changed.loc[later, "units"] + 1000
    new = fc.build_features(changed, ref_end)

    safe = base["date"] <= cut + pd.Timedelta(days=fc.MIN_LAG)
    pd.testing.assert_frame_equal(
        base.loc[safe, fc.FEATURES].reset_index(drop=True),
        new.loc[safe, fc.FEATURES].reset_index(drop=True),
    )
    # sanity: the change must show up in later rows, or this test proves nothing
    assert not base.loc[~safe, "lag_14"].equals(new.loc[~safe, "lag_14"])


def test_unavailable_days_are_missing_in_features():
    df = make_df()
    mask = (df["store_id"] == "CA_1") & (df["item_id"] == "FOODS_3_001")
    idx = df[mask].index[50]
    df.loc[idx, ["units", "unavailable"]] = [0, 1]
    feats = fc.build_features(df, df["date"].min() + pd.Timedelta(days=60))
    s = feats[(feats["store_id"] == "CA_1") & (feats["item_id"] == "FOODS_3_001")].reset_index(drop=True)
    assert np.isnan(s.loc[50 + 14, "lag_14"])
    assert np.isnan(s.loc[50 + 21, "lag_21"])
    assert not np.isnan(s.loc[50 + 15, "lag_14"])            # neighbours are unaffected


def test_split_is_ordered_and_excludes_unavailable():
    df = make_df(n_days=200)
    df.loc[df.index[::37], "unavailable"] = 1
    masks, info = fc.split_masks(df, valid_days=28, test_days=56)
    tr, va, te = (df[masks[k]] for k in ("train", "valid", "test"))
    assert tr["date"].max() < va["date"].min() <= va["date"].max() < te["date"].min()
    assert (tr["unavailable"] == 0).all() and (va["unavailable"] == 0).all()
    assert te["date"].max() == df["date"].max()


def test_predictions_do_not_cross_and_are_not_negative():
    df = make_df(n_days=200)
    masks, info = fc.split_masks(df, valid_days=28, test_days=56)
    df = fc.build_features(df, info["valid_start"] - pd.Timedelta(days=1))
    train, valid, test = df[masks["train"]], df[masks["valid"]], df[masks["test"]]
    models, rounds = fc.train_quantile_models(train, valid, max_rounds=10)
    P = fc.predict_quantiles(models, rounds, test)
    assert P.shape == (len(test), len(fc.QUANTILES))
    assert (np.diff(P, axis=1) >= 0).all()
    assert P.min() >= 0


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("ok  ", t.__name__)
    print(f"\nall {len(tests)} checks passed")