"""Checks for src/scenarios.py using synthetic data whose true dependence is KNOWN.

Run from the project root:
    python tests/test_scenarios.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr
from scipy.stats import gamma

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import scenarios as sc  # noqa: E402

TRUE = {"a": 0.4, "b": 0.5, "c": 0.3, "phi": 0.5}      # known shock strengths used to make fake data


def ar1(rng, prefix, n_days, phi):
    x = np.empty(prefix + (n_days,))
    x[..., 0] = rng.standard_normal(prefix)
    for d in range(1, n_days):
        x[..., d] = phi * x[..., d - 1] + np.sqrt(1 - phi ** 2) * rng.standard_normal(prefix)
    return x


def make_truth_frame(n_days=120, ns=6, ni=12, seed=0, start="2016-01-01"):
    """Forecast table whose quantiles are the TRUE marginals, with actuals drawn from a known copula."""
    rng = np.random.default_rng(seed)
    a, b, c, phi = TRUE["a"], TRUE["b"], TRUE["c"], TRUE["phi"]
    G, S, I = ar1(rng, (), n_days, phi), ar1(rng, (ns,), n_days, phi), ar1(rng, (ni,), n_days, phi)
    E = rng.standard_normal((ns, ni, n_days))
    z = a * G + b * S[:, None, :] + c * I[None, :, :] + np.sqrt(1 - a * a - b * b - c * c) * E
    mean = rng.uniform(6, 25, size=(ns, ni, 1)) * np.ones(n_days)
    shape = 6.0
    y = np.rint(gamma.ppf(ndtr(z), a=shape, scale=mean / shape))
    dates = pd.date_range(start, periods=n_days)
    rows = []
    for s in range(ns):
        for i in range(ni):
            df = pd.DataFrame({"store_id": f"S{s}", "item_id": f"I{i:02d}", "date": dates,
                               "units": y[s, i], "unavailable": 0})
            for q, col in zip(sc.QUANTILES, sc.QCOLS):
                df[col] = gamma.ppf(q, a=shape, scale=mean[s, i] / shape)
            rows.append(df)
    return pd.concat(rows, ignore_index=True)


def test_quantile_and_cdf_are_inverses():
    rng = np.random.default_rng(1)
    V = sc.make_knots(np.sort(rng.uniform(1, 30, size=(200, 7)), axis=1))
    u = rng.uniform(0.002, 0.997, size=200)
    x = sc.quantile_fn(u, V)
    assert np.allclose(sc.cdf_fn(x, V), u, atol=1e-6)


def test_quantile_function_passes_through_the_knots():
    q = np.array([[2.0, 3.0, 5.0, 8.0, 12.0, 17.0, 20.0]])
    V = sc.make_knots(q)
    for p, expected in zip(sc.QUANTILES, q[0]):
        assert abs(sc.quantile_fn(np.array([p]), V)[0] - expected) < 1e-9
    assert sc.quantile_fn(np.array([0.5]), V)[0] == 8.0


def test_sampling_preserves_the_marginals():
    q = np.array([[2.0, 3.0, 5.0, 8.0, 12.0, 17.0, 20.0]])
    V = sc.make_knots(q)
    u = np.random.default_rng(2).uniform(size=400_000)
    x = sc.quantile_fn(u, V)
    for p, v in zip(sc.QUANTILES, q[0]):
        assert abs((x <= v).mean() - p) < 0.004
    assert x.min() >= 0


def test_fit_recovers_known_dependence():
    frame = make_truth_frame(n_days=150, ns=8, ni=15, seed=3)
    p = sc.fit_dependence_from_frame(frame, seed=0)
    assert abs(p["rho_chain"] - TRUE["a"] ** 2) < 0.07
    assert abs(p["rho_store"] - (TRUE["a"] ** 2 + TRUE["b"] ** 2)) < 0.07
    assert abs(p["rho_item"] - (TRUE["a"] ** 2 + TRUE["c"] ** 2)) < 0.07
    assert abs(p["phi"] - TRUE["phi"]) < 0.2
    assert p["phi_noise"] < 0.2          # in this fake data each cell's own noise has no persistence


def test_generator_shapes_seed_and_ranges():
    frame = make_truth_frame(n_days=14, ns=4, ni=6, seed=4)
    params = {"a": 0.4, "b": 0.5, "c": 0.3, "phi": 0.5}
    s1 = sc.generate_scenarios(frame, params, n_scenarios=50, seed=7)
    s2 = sc.generate_scenarios(frame, params, n_scenarios=50, seed=7)
    s3 = sc.generate_scenarios(frame, params, n_scenarios=50, seed=8)
    assert s1.demand.shape == (50, 4, 6, 14)
    assert (s1.demand == s2.demand).all() and not (s1.demand == s3.demand).all()
    assert s1.demand.min() >= 0 and np.issubdtype(s1.demand.dtype, np.integer)


def test_shared_shocks_widen_the_total_but_independence_does_not():
    frame = make_truth_frame(n_days=14, ns=6, ni=12, seed=5)
    params = {"a": 0.4, "b": 0.5, "c": 0.3, "phi": 0.5}
    shared = sc.generate_scenarios(frame, params, 400, seed=1).demand.sum(axis=(1, 2, 3))
    indep = sc.generate_scenarios(frame, params, 400, seed=1, independent=True).demand.sum(axis=(1, 2, 3))
    assert shared.std() > 2.0 * indep.std()                 # correlated risk does not average away
    assert abs(shared.mean() - indep.mean()) / indep.mean() < 0.03   # but the average demand is the same


def test_incomplete_window_is_rejected():
    frame = make_truth_frame(n_days=14, ns=3, ni=4, seed=6).iloc[:-1]
    try:
        sc.generate_scenarios(frame, {"a": 0.4, "b": 0.5, "c": 0.3, "phi": 0.5})
    except ValueError:
        return
    raise AssertionError("an incomplete window should raise ValueError")


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("ok  ", t.__name__)
    print(f"\nall {len(tests)} checks passed")