"""Checks for src/pipeline.py (the end-to-end prototype). Uses a tiny synthetic problem.

Run from the project root:
    python tests/test_pipeline.py
"""
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline as pl  # noqa: E402
import simulator as sm  # noqa: E402
from test_simulator import make_frame  # noqa: E402

PARAMS = {"a": 0.15, "b": 0.15, "c": 0.20, "phi": 0.6, "phi_noise": 0.26}


def test_choose_plan():
    front = np.array([[-100.0, 50, -20], [-80, 10, -30], [-60, 5, -10], [-90, 20, -35]])
    assert pl.choose_plan(front, "profit") == 0
    assert pl.choose_plan(front, "waste") == 2
    assert pl.choose_plan(front, "risk") == 3
    assert pl.choose_plan(front, "balanced") in (1, 3)           # neither extreme
    ref = np.array([-85.0, 30, -25])                              # only plan 3 is at least as good on all three goals
    ok = [i for i in range(len(front)) if (front[i] <= ref).all()]
    assert ok == [3]                                              # only plan 3 matches or beats the reference everywhere
    assert pl.choose_plan(front, "upgrade", reference=ref) == 3
    ref2 = np.array([-70.0, 30, -5])                              # several qualify: pick the most profitable of them
    assert pl.choose_plan(front, "upgrade", reference=ref2) == 3
    impossible = np.array([-500.0, 0, -500])                      # nothing qualifies: falls back to balanced
    assert pl.choose_plan(front, "upgrade", reference=impossible) == pl.choose_plan(front, "balanced")
    try:
        pl.choose_plan(front, "fastest")
        raise AssertionError("expected ValueError")
    except ValueError:
        pass


def test_stage_skipping():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        assert pl.pending_stages(root) == ["data_prep.py", "forecaster.py", "scenarios.py"]
        for _, outs in pl.stages(root)[:2]:
            for o in outs:
                o.parent.mkdir(parents=True, exist_ok=True)
                o.write_text("x")
        assert pl.pending_stages(root) == ["scenarios.py"]
        assert pl.pending_stages(root, force=True) == ["data_prep.py", "forecaster.py", "scenarios.py"]
        for _, outs in pl.stages(root)[2:]:
            for o in outs:
                o.parent.mkdir(parents=True, exist_ok=True)
                o.write_text("x")
        assert pl.pending_stages(root) == []


def test_plan_table_matches_plan():
    data, window = make_frame()
    pb = sm.build_problem(window, data)
    rng = np.random.default_rng(0)
    plan = rng.integers(0, 5, pb.shape)
    t = pl.plan_table(plan, pb)
    assert len(t) == plan.size and list(t.columns) == ["store_id", "item_id", "date", "cases", "units",
                                                      "forecast_median", "forecast_q90"]
    assert (t["units"] == t["cases"] * 6).all()
    s, i, d = 1, 2, 5                                            # spot-check one cell against the array
    row = t[(t["store_id"] == pb.stores[s]) & (t["item_id"] == pb.items[i]) & (t["date"] == pb.dates[d].date())]
    assert len(row) == 1 and row["cases"].iloc[0] == plan[s, i, d]
    assert abs(row["forecast_median"].iloc[0] - round(pb.q[s, i, d, 3], 1)) < 1e-9


def test_recommend_from_small():
    data, window = make_frame()
    pb = sm.build_problem(window, data)
    out = pl.recommend_from(pb, window, PARAMS, "upgrade", pop_size=10, generations=3, n_scenarios=8,
                            held_out=30, seed=0, verbose=False)
    assert out["plan"].shape == pb.shape and out["n_front"] >= 1
    assert all((v == 0).all() for v in sm.violations(out["plan"][None], pb).values())
    assert set(out["compare"]) == {"recommended plan", "order the median forecast (q50)", "order the 75% forecast (q75)"}
    assert out["util"]["spend_vs_budget"] <= 1.0 + 1e-9 and out["util"]["busiest_truck_day"] <= 1.0 + 1e-9
    text = pl.summary_text(out, 0, window["date"].min(), "upgrade", pb)
    assert "Recommended plan" in text and "Constraints (all satisfied)" in text
    again = pl.recommend_from(pb, window, PARAMS, "upgrade", pop_size=10, generations=3, n_scenarios=8,
                              held_out=30, seed=0, verbose=False)
    assert (again["plan"] == out["plan"]).all()                  # reproducible
    for pref in ("balanced", "profit", "waste", "risk"):                      # every preference yields a legal plan
        o = pl.recommend_from(pb, window, PARAMS, pref, pop_size=10, generations=2, n_scenarios=8,
                              held_out=30, seed=1, verbose=False)
        assert all((v == 0).all() for v in sm.violations(o["plan"][None], pb).values())


def test_search_then_present_separately():
    data, window = make_frame()
    pb = sm.build_problem(window, data)
    plans, front = pl.search_front(pb, window, PARAMS, pop_size=10, generations=3, n_scenarios=8, held_out=30, seed=0,
                                   verbose=False)
    assert plans.shape[1:] == pb.shape and front.shape == (len(plans), 3)
    outs = {pref: pl.present_plan(pb, window, PARAMS, plans, front, pref, held_out=30) for pref in pl.PREFERENCES}
    assert outs["profit"]["compare"]["recommended plan"]["profit"] >= outs["waste"]["compare"]["recommended plan"]["profit"] - 1e-9
    assert outs["waste"]["compare"]["recommended plan"]["waste"] <= outs["profit"]["compare"]["recommended plan"]["waste"] + 1e-9


TESTS = [test_choose_plan, test_stage_skipping, test_plan_table_matches_plan, test_recommend_from_small, test_search_then_present_separately]

if __name__ == "__main__":
    for t in TESTS:
        t()
        print(f"PASS  {t.__name__}")
    print(f"\nAll {len(TESTS)} pipeline checks passed.")