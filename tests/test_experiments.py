"""Checks for src/experiments.py using a tiny synthetic problem (runs in under a minute).

Run from the project root:
    python tests/test_experiments.py
"""
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import experiments as ex  # noqa: E402
import optimiser as op  # noqa: E402
import scenarios as sc  # noqa: E402
import simulator as sm  # noqa: E402
from test_simulator import make_frame  # noqa: E402

PARAMS = {"a": 0.15, "b": 0.15, "c": 0.20, "phi": 0.6, "phi_noise": 0.26}
TINY = dict(pop=8, gens=3, scenarios=8, heldout=30, conv_scenarios=20, conv_every=1)


def tiny():
    data, window = make_frame()
    pb = sm.build_problem(window, data)
    demand_h = sc.generate_scenarios(window, PARAMS, TINY["heldout"], seed=777).demand
    demand_c = sc.generate_scenarios(window, PARAMS, TINY["conv_scenarios"], seed=888).demand
    return pb, window, demand_h, demand_c


def test_critical_ratio():
    assert abs(ex.critical_ratio(sm.Economics()) - 0.4) < 1e-12
    cheap = sm.Economics(cost_frac=0.4)
    assert ex.critical_ratio(cheap) > 0.4            # cheaper stock -> order more


def test_random_search():
    pb, window, demand_h, demand_c = tiny()
    plans, F = ex.random_search(pb, 150, 10, seed=1, demand=demand_c, chunk=40)
    assert 1 <= len(plans) <= 10 and plans.shape[1:] == pb.shape
    assert all((x == 0).all() for x in sm.violations(plans, pb).values())
    assert (op.non_dominated_sort(F) == 0).all()                 # everything kept is on the front
    check = sm.objectives(sm.simulate(plans, demand_c, pb), pb.econ.cvar_alpha)
    assert np.allclose(check, F)                                  # stored objectives match a fresh evaluation
    plans2, _ = ex.random_search(pb, 150, 10, seed=1, demand=demand_c, chunk=40)
    assert (plans == plans2).all()                                # deterministic for a seed


def test_hypervolume_helpers():
    A = np.array([[1.0, 4, 1], [2, 2, 2], [4, 1, 1]])
    B = np.array([[2.0, 5, 2], [3, 3, 3]])                        # clearly worse
    lo, ref = ex.reference_box([A, B])
    hv_a, hv_b = ex.hv_norm(A, lo, ref, 50_000), ex.hv_norm(B, lo, ref, 50_000)
    assert 0 <= hv_b < hv_a <= 1
    assert ex.dominated_share(B, A) == 1.0 and ex.dominated_share(A, B) == 0.0


def test_run_methods_and_pairing():
    pb, window, demand_h, demand_c = tiny()
    out = ex.run_methods(pb, window, PARAMS, 0, TINY, demand_h, demand_c)
    assert out["ga_obj"].shape == (TINY["pop"], 3) and out["start_obj"].shape == (TINY["pop"], 3)
    assert out["rs_obj"].shape[1] == 3 and len(out["rs_obj"]) <= TINY["pop"]
    assert out["n_evals"] == TINY["pop"] + TINY["gens"] * 2 * TINY["pop"]
    assert list(out["conv_gen"]) == [0, 1, 2, 3] and out["conv_obj"].shape == (4, TINY["pop"], 3)
    # generation 0 of the GA is exactly the "starting plans" population
    start_pop = op.initial_population(pb, TINY["pop"], np.random.default_rng(0))
    again = sm.objectives(sm.simulate(start_pop, demand_c, pb), pb.econ.cvar_alpha)
    assert np.allclose(out["conv_obj"][0], again)
    out2 = ex.run_methods(pb, window, PARAMS, 0, TINY, demand_h, demand_c)
    assert np.allclose(out["ga_obj"], out2["ga_obj"])             # reproducible


def test_baselines_and_analyse_end_to_end():
    pb, window, demand_h, demand_c = tiny()
    ml_stand_in = sm.repair(op.level_plan(pb, 0.4), pb)
    base = ex.baseline_arrays(pb, ml_stand_in, demand_h)
    assert base["simple_obj"].shape == (4, 3) and base["ml_obj"].shape == (1, 3)
    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp) / "exp"
        ex.save_npz(out_dir / "w0_base.npz", base, TINY)
        for seed in range(3):
            ex.save_npz(out_dir / f"w0_s{seed}.npz", ex.run_methods(pb, window, PARAMS, seed, TINY, demand_h, demand_c), TINY)
        df, tests, dom = ex.analyse(out_dir, Path(tmp) / "res", hv_samples=20_000)
        assert set(df["method"]) == set(ex.METHODS) and len(df) == 3 * len(ex.METHODS)
        assert df["hv"].between(0, 1).all()
        assert set(tests["rival"]) == set(ex.METHODS[1:]) and tests["n_pairs"].max() == 3
        assert (Path(tmp) / "res" / "experiments_summary.csv").exists()
        assert (Path(tmp) / "res" / "experiments_convergence.png").exists()
        # resumability: a stale temp file or a rerun must not break loading
        runs, b = ex.load_results(out_dir)
        assert len(runs) == 3 and 0 in b


def test_noml_variant_and_analysis():
    pb, window, demand_h, demand_c = tiny()
    window_base = window.copy()
    window_base[sc.QCOLS] = window[sc.QCOLS].to_numpy() * 0.85           # stand-in for the weekday baseline
    out = ex.run_noml(pb, window_base, PARAMS, 0, TINY, demand_h)
    assert out["noml_obj"].shape == (TINY["pop"], 3) and out["noml_seconds"] >= 0
    assert (pb.q == sc.window_cubes(window)[4]).all()                   # the original problem is untouched
    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp) / "exp"
        base = ex.baseline_arrays(pb, sm.repair(op.level_plan(pb, 0.4), pb), demand_h)
        ex.save_npz(out_dir / "w0_base.npz", base, TINY)
        for seed in range(3):
            ex.save_npz(out_dir / f"w0_s{seed}.npz", ex.run_methods(pb, window, PARAMS, seed, TINY, demand_h, demand_c), TINY)
        # the no-ML file is added LATER and for only two seeds: nothing else needs rerunning
        for seed in range(2):
            ex.save_npz(out_dir / f"w0_s{seed}_noml.npz", ex.run_noml(pb, window_base, PARAMS, seed, TINY, demand_h), TINY)
        df, tests, dom = ex.analyse(out_dir, Path(tmp) / "res", hv_samples=20_000)
        assert ex.NOML in set(df["method"]) and (df["method"] == ex.NOML).sum() == 2
        assert (df["method"] == "GA").sum() == 3
        row = tests[(tests["rival"] == ex.NOML) & (tests["scope"] == "all windows")].iloc[0]
        assert row["n_pairs"] == 2                                       # only seeds with both results are paired


def test_pure_variant_and_analysis():
    pb, window, demand_h, demand_c = tiny()
    window_base = window.copy()
    window_base[sc.QCOLS] = window[sc.QCOLS].to_numpy() * 0.85
    out = ex.run_pure(pb, window_base, PARAMS, 0, TINY, demand_h)
    assert out["pure_obj"].shape == (TINY["pop"], 3) and out["pure_seconds"] >= 0
    assert (pb.q == sc.window_cubes(window)[4]).all()                   # original problem untouched (incl. bounds)
    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp) / "exp"
        base = ex.baseline_arrays(pb, sm.repair(op.level_plan(pb, 0.4), pb), demand_h)
        ex.save_npz(out_dir / "w0_base.npz", base, TINY)
        for seed in range(2):
            ex.save_npz(out_dir / f"w0_s{seed}.npz", ex.run_methods(pb, window, PARAMS, seed, TINY, demand_h, demand_c), TINY)
            ex.save_npz(out_dir / f"w0_s{seed}_noml.npz", ex.run_noml(pb, window_base, PARAMS, seed, TINY, demand_h), TINY)
            ex.save_npz(out_dir / f"w0_s{seed}_pure.npz", ex.run_pure(pb, window_base, PARAMS, seed, TINY, demand_h), TINY)
            ex.save_npz(out_dir / f"w0_s{seed}_sa.npz", ex.run_sa(pb, window, PARAMS, seed, TINY, demand_h), TINY)
            ex.save_npz(out_dir / f"w0_s{seed}_ga2.npz", ex.run_ga2(pb, window, PARAMS, seed, TINY, demand_h), TINY)
            ex.save_npz(out_dir / f"w0_s{seed}_sa2.npz", ex.run_sa(pb, window, PARAMS, seed, TINY, demand_h, improved=True), TINY)
        runs, _ = ex.load_results(out_dir)
        assert all("noml_obj" in z and "pure_obj" in z and "sa_obj" in z and "sa2_obj" in z and "ga2_obj" in z for z in runs.values())   # extras attach
        df, tests, dom = ex.analyse(out_dir, Path(tmp) / "res", hv_samples=20_000)
        assert ex.PURE in set(df["method"]) and ex.NOML in set(df["method"])
        assert ((tests["rival"] == ex.PURE) & (tests["scope"] == "all windows")).any()
        assert "pure_dominated" in dom.columns and ex.SA in set(df["method"]) and "sa_dominated" in dom.columns
        assert ex.SA2 in set(df["method"]) and "sa2_dominated" in dom.columns
        assert ex.GA2 in set(df["method"]) and "ga2_dominated" in dom.columns


def test_extended_runs_and_analysis():
    pb, window, demand_h, demand_c = tiny()
    ext = dict(TINY, xpop=10, xgens=3, xscen=8)
    out = ex.run_ga3(pb, window, PARAMS, 0, ext, demand_h, plus=True)
    ctl = ex.run_ga3(pb, window, PARAMS, 0, ext, demand_h, plus=False)
    assert out["ga3_obj"].shape == (10, 3) and ctl["ga3p_obj"].shape == (10, 3)
    assert list(out["ga3_budget"]) == [10, 3, 8]
    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp) / "exp"
        base = ex.baseline_arrays(pb, sm.repair(op.level_plan(pb, 0.4), pb), demand_h)
        ex.save_npz(out_dir / "w0_base.npz", base, TINY)
        for seed in range(2):
            ex.save_npz(out_dir / f"w0_s{seed}.npz", ex.run_methods(pb, window, PARAMS, seed, TINY, demand_h, demand_c), TINY)
        df0, _, _ = ex.analyse(out_dir, Path(tmp) / "res0", hv_samples=20_000)
        for seed in range(2):
            ex.save_npz(out_dir / f"w0_s{seed}_ga3.npz", ex.run_ga3(pb, window, PARAMS, seed, ext, demand_h, True), TINY)
            ex.save_npz(out_dir / f"w0_s{seed}_ga3p.npz", ex.run_ga3(pb, window, PARAMS, seed, ext, demand_h, False), TINY)
        df, tests, dom = ex.analyse(out_dir, Path(tmp) / "res", hv_samples=20_000)
        assert ex.GA3 in set(df["method"]) and ex.GA3P in set(df["method"])
        assert not tests["rival"].isin([ex.GA3, ex.GA3P]).any()          # extended runs are not "rivals of the GA"
        ext_tests = __import__("pandas").read_csv(Path(tmp) / "res" / "experiments_extended_tests.csv")
        assert set(ext_tests["first"]) == {ex.GA3, ex.GA3P} and (ext_tests["n_pairs"] == 2).all()
        assert "ga_dominated_by_ga3" in dom.columns
        # the earlier methods' numbers must not move when the extended runs are added (same reference box)
        a = df0[df0["method"] == "GA"].set_index(["window", "seed"])["hv"]
        b = df[df["method"] == "GA"].set_index(["window", "seed"])["hv"]
        assert np.allclose(a.sort_index().to_numpy(), b.sort_index().to_numpy())


def test_noml_check_and_bias():
    assert abs(ex.bias_ratio(np.array([[10.0, 20]]), np.array([[True, True]]), np.array([[20.0, 20]])) - 0.75) < 1e-12
    assert abs(ex.bias_ratio(np.array([[10.0, 99]]), np.array([[True, False]]), np.array([[20.0, 1]])) - 0.5) < 1e-12
    pb, window, demand_h, demand_c = tiny()
    window_base = window.copy()
    window_base[sc.QCOLS] = window[sc.QCOLS].to_numpy() * 0.85
    runs = [ex.run_noml(pb, window_base, PARAMS, seed, TINY, demand_h) for seed in range(2)]
    out = ex.noml_check(pb, window_base, demand_h, runs)
    assert set(out) >= {"bias_forecaster", "bias_weekday_baseline", "baseline_rules_expected_profit",
                        "ga_no_ml_expected_profit", "baseline_rules_real_profit", "ga_no_ml_real_profit"}
    assert out["ga_no_ml_expected_profit"] > 0 and out["baseline_rules_expected_profit"] > 0


TESTS = [test_critical_ratio, test_random_search, test_hypervolume_helpers, test_run_methods_and_pairing,
         test_baselines_and_analyse_end_to_end, test_noml_variant_and_analysis, test_pure_variant_and_analysis, test_extended_runs_and_analysis, test_noml_check_and_bias]

if __name__ == "__main__":
    for t in TESTS:
        t()
        print(f"PASS  {t.__name__}")
    print(f"\nAll {len(TESTS)} experiment checks passed.")