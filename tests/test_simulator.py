"""Checks for src/simulator.py. Most use tiny cases whose answers are worked out by hand.

Run from the project root:
    python tests/test_simulator.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import simulator as sm  # noqa: E402
import scenarios as sc  # noqa: E402

PRICE, COST, TRANS, PEN = 10.0, 7.0, 0.5, 2.5      # price 10, cost 70%, transport 5%, penalty 25%


def tiny_problem(nd=4, ns=1, ni=1, shelf=3, pack=1, truck=100, depot=100, budget=1e9):
    econ = sm.Economics(shelf_life=shelf, case_pack=pack)
    q = np.ones((ns, ni, nd, 7))
    return sm.Problem(
        econ, [f"S{i}" for i in range(ns)], [f"I{i}" for i in range(ni)], list(range(nd)),
        price=np.full((ns, ni, nd), PRICE), cost=np.full((ns, ni), COST), transport=np.full((ns, ni), TRANS),
        truck_cap=np.full(ns, truck), depot_cap=np.full(ni, depot), budget=budget, q=q,
        upper=np.full((ns, ni, nd), 1000), actual=np.zeros((ns, ni, nd)), available=np.ones((ns, ni, nd), bool))


def run(orders, demand, **kw):
    nd = len(orders)
    pb = tiny_problem(nd=nd, **kw)
    plan = np.array(orders).reshape(1, 1, 1, nd)
    dem = np.array(demand).reshape(1, 1, 1, nd)
    return sm.simulate(plan, dem, pb), pb


def close(a, b):
    return abs(float(np.squeeze(a)) - float(b)) < 1e-9


def test_hand_example():
    # order 10 on day 0; demand 3,3,1,1; shelf life 3 -> sold 3+3+1, 3 expire at end of day 2, day 3 loses 1
    r, _ = run([10, 0, 0, 0], [3, 3, 1, 1])
    assert close(r["sold_units"], 7) and close(r["lost_units"], 1)
    assert close(r["waste_units"], 3) and close(r["waste_cost"], 21)
    # revenue 70, purchase 70, transport 5, penalty 2.5, nothing left over
    assert close(r["profit"], 70 - 70 - 5 - 2.5)
    assert close(r["leftover_units"], 0) and close(r["fill_rate"], 7 / 8)


def test_fifo_not_lifo():
    # 5 arrive day 0, 5 more day 1; demand 3 on day 1 must come from the OLDER batch
    r, _ = run([5, 5, 0], [0, 3, 0])
    assert close(r["waste_units"], 2), r["waste_units"]      # the 2 old units left over expire (LIFO would waste 5)
    assert close(r["sold_units"], 3)


def test_terminal_value():
    # 6 units, 1 day, no demand: after the day they have 2 of 3 days of life left -> 6*7*2/3
    r, _ = run([6], [0])
    assert close(r["terminal"], 28) and close(r["leftover_units"], 6)
    assert close(r["profit"], 28 - 42 - 3)                    # no revenue; purchase 42, transport 3


def test_shelf_life_one_day():
    r, _ = run([4, 0], [2, 2], shelf=1)
    assert close(r["sold_units"], 2) and close(r["waste_units"], 2) and close(r["lost_units"], 2)


def test_conservation():
    rng = np.random.default_rng(1)
    pb = tiny_problem(nd=14, ns=3, ni=4, pack=6)
    plans = rng.integers(0, 6, size=(5, 3, 4, 14))
    dem = rng.integers(0, 25, size=(7, 3, 4, 14))
    r = sm.simulate(plans, dem, pb)
    assert np.allclose(r["ordered_units"], r["sold_units"] + r["waste_units"] + r["leftover_units"])
    assert np.allclose(r["sold_units"] + r["lost_units"], dem.sum(axis=(1, 2, 3))[None, :])


def test_batch_equals_single_and_chunking():
    rng = np.random.default_rng(2)
    pb = tiny_problem(nd=5, ns=2, ni=3, pack=6)
    plans = rng.integers(0, 5, size=(4, 2, 3, 5))
    dem = rng.integers(0, 25, size=(9, 2, 3, 5))
    full = sm.simulate(plans, dem, pb)
    tiny_chunks = sm.simulate(plans, dem, pb, max_cells=50)          # forces many small chunks
    assert np.allclose(full["profit"], tiny_chunks["profit"])
    for p in range(4):
        one = sm.simulate(plans[p], dem, pb)
        assert np.allclose(one["profit"][0], full["profit"][p])
        assert np.allclose(one["waste_cost"][0], full["waste_cost"][p])


def test_objectives_cvar():
    res = {"profit": np.array([[10.0, 20, 30, 40, 50, 60, 70, 80, 90, 100],
                               [100.0, 100, 100, 100, 100, 100, 100, 100, 100, 100]]),
           "waste_cost": np.array([[1.0] * 10, [2.0] * 10])}
    o = sm.objectives(res, alpha=0.90)           # worst 10% of 10 scenarios = the single worst one
    assert np.allclose(o[:, 0], [-55, -100]) and np.allclose(o[:, 1], [1, 2])
    assert np.allclose(o[:, 2], [-10, -100])
    o2 = sm.objectives(res, alpha=0.80)          # worst two
    assert np.isclose(o2[0, 2], -15)


def test_repair_properties():
    rng = np.random.default_rng(3)
    ns, ni, nd = 4, 6, 7
    pb = tiny_problem(nd=nd, ns=ns, ni=ni, pack=6, truck=20, depot=15)
    pb.upper = np.full((ns, ni, nd), 30)
    pb.budget = 0.5 * 6 * COST * 20 * ns * nd * 0.6
    plans = rng.integers(0, 40, size=(10, ns, ni, nd))
    fixed = sm.repair(plans, pb)
    assert (fixed <= np.clip(plans, 0, pb.upper[None])).all() and (fixed >= 0).all()
    v = sm.violations(fixed, pb)
    assert all((x == 0).all() for x in v.values()), v
    assert (sm.violations(plans, pb)["depot"] > 0).all()            # the raw plans really were illegal
    # a legal plan is left alone
    legal = np.ones((ns, ni, nd), dtype=int)
    pb2 = tiny_problem(nd=nd, ns=ns, ni=ni, pack=6, truck=100, depot=100)
    assert (sm.repair(legal, pb2) == legal).all()
    # repair is idempotent
    assert (sm.repair(fixed, pb) == fixed).all()


def test_repair_budget_only():
    pb = tiny_problem(nd=2, pack=1, budget=7.0 * 10)               # can afford exactly 10 units
    out = sm.repair(np.array([[[[20, 0]]]]), pb)
    assert sm.spend(out, pb)[0] <= pb.budget + 1e-9 and out.sum() == 10


def make_frame(ns=2, ni=3, hist=30, nd=14, start="2016-01-01"):
    dates = pd.date_range(start, periods=hist + nd)
    rows, frows = [], []
    for s in range(ns):
        for i in range(ni):
            for k, d in enumerate(dates):
                u = 10 + i
                rows.append(dict(store_id=f"S{s}", item_id=f"I{i}", date=d, units=u, sell_price=5.0 + i,
                                 unavailable=0))
                if k >= hist:
                    f = dict(store_id=f"S{s}", item_id=f"I{i}", date=d, units=u, unavailable=0)
                    for q, name in zip([0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95], sc.QCOLS):
                        f[name] = u * (0.5 + q)
                    frows.append(f)
    return pd.DataFrame(rows), pd.DataFrame(frows)


def test_build_problem():
    data, window = make_frame()
    pb = sm.build_problem(window, data)
    assert pb.shape == (2, 3, 14)
    assert np.allclose(pb.cost[0], [0.7 * 5, 0.7 * 6, 0.7 * 7])
    assert np.allclose(pb.price[1, 2], 7.0)
    # typical store demand = 10+11+12 = 33 units/day -> floor(1.25*33/6) = 6 cases
    assert (pb.truck_cap == 6).all()
    # item 0 typical chain demand = 20 -> floor(1.15*20/6) = 3
    assert pb.depot_cap[0] == 3
    # budget = 1.1 * sum(median * cost); median = u*(0.5+0.5)=u
    expect = 1.1 * sum(14 * 2 * (10 + i) * 0.7 * (5 + i) for i in range(3))
    assert np.isclose(pb.budget, expect)
    assert pb.upper.min() >= 1 and pb.actual.shape == pb.shape
    # a window with a missing row is rejected by the shared cube builder
    try:
        sm.build_problem(window.iloc[1:], data)
        raise AssertionError("expected ValueError")
    except ValueError:
        pass


def test_replay_and_quantile_plan():
    data, window = make_frame()
    pb = sm.build_problem(window, data)
    plan = sm.quantile_plan(pb, 0.5)
    assert plan.shape == pb.shape
    rep = sm.replay(plan[None], pb)
    assert rep["profit"].shape == (1, 1)
    assert np.isclose(rep["sold_units"][0, 0] + rep["lost_units"][0, 0], pb.actual.sum())


TESTS = [test_hand_example, test_fifo_not_lifo, test_terminal_value, test_shelf_life_one_day, test_conservation,
         test_batch_equals_single_and_chunking, test_objectives_cvar, test_repair_properties,
         test_repair_budget_only, test_build_problem, test_replay_and_quantile_plan]

if __name__ == "__main__":
    for t in TESTS:
        t()
        print(f"PASS  {t.__name__}")
    print(f"\nAll {len(TESTS)} simulator checks passed.")