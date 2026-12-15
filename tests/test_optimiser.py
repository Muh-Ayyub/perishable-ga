"""Checks for src/optimiser.py (the NSGA-II building blocks and the plan operators).

Run from the project root:
    python tests/test_optimiser.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import optimiser as op  # noqa: E402
import simulator as sm  # noqa: E402
from test_simulator import tiny_problem  # noqa: E402


def test_non_dominated_sort():
    F = np.array([[1, 5], [2, 3], [4, 1],      # front 0: trade-offs
                  [2, 4], [3, 3],              # front 1 (dominated by [2,3] / [1,5]... see below)
                  [5, 5]])                     # front 2
    r = op.non_dominated_sort(F)
    assert list(r[:3]) == [0, 0, 0]
    assert r[3] == 1 and r[4] == 1 and r[5] == 2
    assert op.non_dominated_sort(np.array([[1.0, 1.0], [1.0, 1.0]])).tolist() == [0, 0]   # equal points


def test_crowding_distance():
    F = np.array([[0.0, 4], [1, 3], [2, 2], [4, 0]])
    d = op.crowding_distance(F)
    assert np.isinf(d[0]) and np.isinf(d[3])
    # the middle points are finite and the one in the bigger gap is larger
    assert np.isfinite(d[1]) and np.isfinite(d[2])
    assert np.isclose(d[1], 0.5 + 0.5) and np.isclose(d[2], 0.75 + 0.75)


def test_select_survivors_and_tournament():
    F = np.array([[1, 5], [2, 3], [4, 1], [2, 4], [3, 3], [5, 5]], float)
    keep = op.select_survivors(F, 3)
    assert set(keep) == {0, 1, 2}                                  # exactly the first front
    keep4 = op.select_survivors(F, 4)
    assert set(keep4) >= {0, 1, 2} and len(keep4) == 4
    ranks = np.array([0, 1]); crowd = np.array([0.0, 5.0])
    rng = np.random.default_rng(0)
    picks = op.tournament(ranks, crowd, 2000, rng)
    # rank 0 wins every contest it enters; index 1 only wins when it meets itself
    assert (picks == 0).mean() > 0.7
    same_rank = op.tournament(np.array([0, 0]), np.array([1.0, 9.0]), 2000, rng)
    assert (same_rank == 1).mean() > 0.7                           # tie on rank: larger crowding wins


def test_nsga2_on_toy_problem():
    # 5 integer genes in 0..10; f1 = sum x^2, f2 = sum (x-5)^2 -> every gene should end up in [0, 5]
    rng = np.random.default_rng(0)
    pop = rng.integers(0, 11, (40, 5))

    def evaluate(p, g):
        return np.column_stack([(p ** 2).sum(1), ((p - 5) ** 2).sum(1)]).astype(float)

    def children(p, ranks, crowd, rng):
        a, b = p[op.tournament(ranks, crowd, len(p), rng)], p[op.tournament(ranks, crowd, len(p), rng)]
        c = np.where(rng.random(p.shape) < 0.5, a, b)
        c = c + (rng.random(p.shape) < 0.2) * rng.choice([-1, 1], p.shape)
        return np.clip(c, 0, 10)

    pop, F = op.nsga2(pop, evaluate, children, 60, rng)
    front = pop[op.non_dominated_sort(F) == 0]
    assert ((front >= 0) & (front <= 5)).mean() > 0.97, front
    assert F[:, 0].min() < 10 and F[:, 1].min() < 10                # both extremes explored


def test_hypervolume():
    lo, ref = np.zeros(3), np.full(3, 2.0)
    hv = op.hypervolume(np.array([[1.0, 1, 1]]), lo, ref, 80_000, 0)
    assert abs(hv - 1.0) < 0.06                                      # box from (1,1,1) to (2,2,2) = 1
    hv2 = op.hypervolume(np.array([[1.0, 1, 1], [1.5, 1.5, 1.5]]), lo, ref, 80_000, 0)
    assert abs(hv2 - hv) < 1e-9                                      # a dominated point adds nothing
    hv3 = op.hypervolume(np.array([[0.0, 0, 0]]), lo, ref, 80_000, 0)
    assert abs(hv3 - 8.0) < 1e-9


def small_problem(seed=0):
    ns, ni, nd = 3, 4, 7
    pb = tiny_problem(nd=nd, ns=ns, ni=ni, pack=6, truck=12, depot=8)
    rng = np.random.default_rng(seed)
    mu = rng.uniform(8, 25, (ns, ni, 1)) * np.linspace(0.9, 1.2, nd)[None, None, :]
    from scipy.stats import poisson
    pb.q = np.stack([poisson.ppf(q, mu) for q in (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)], axis=-1)
    pb.upper = np.maximum(1, np.ceil(1.25 * pb.q[..., -1] / 6)).astype(int)
    pb.budget = 1e9
    return pb, mu


def test_level_plan_and_initial_population():
    pb, _ = small_problem()
    lo, hi = op.level_plan(pb, 0.25), op.level_plan(pb, 0.90)
    assert (hi >= lo).all() and lo.shape == pb.shape
    exact = op.level_plan(pb, 0.5)
    assert (exact == np.rint(pb.q[..., 3] / 6)).all()
    pop = op.initial_population(pb, 20, np.random.default_rng(0))
    assert pop.shape == (20,) + pb.shape
    v = sm.violations(pop, pb)
    assert all((x == 0).all() for x in v.values())
    assert (pop >= 0).all() and (pop <= pb.upper[None]).all()


def test_children_are_legal_and_mixed():
    pb, _ = small_problem()
    rng = np.random.default_rng(1)
    pop = op.initial_population(pb, 20, rng)
    ranks, crowd = np.zeros(20, int), np.zeros(20)
    kids = op.make_children_fn(pb)(pop, ranks, crowd, rng)
    assert kids.shape == pop.shape and (kids >= 0).all() and (kids <= pb.upper[None]).all()
    assert all((x == 0).all() for x in sm.violations(kids, pb).values())
    assert (kids != pop).any()                                       # something actually changed
    # with every mutation switched off a child is a mix of two parents' rows (caps relaxed so repair cuts nothing)
    pb.depot_cap[:] = 10_000
    pb.truck_cap[:] = 10_000
    quiet = op.make_children_fn(pb, p_gene=0.0, p_series=0.0, n_transfers=0, p_relevel_row=0.0, p_relevel_item=0.0)
    kids0 = quiet(pop, ranks, crowd, rng)
    for k in kids0:
        rows = k.reshape(-1, pb.shape[2])
        assert all(any((r == p.reshape(-1, pb.shape[2])[i]).all() for p in pop) for i, r in enumerate(rows))


def test_relevel_mutation_jumps_to_quantile_plans():
    pb, _ = small_problem()
    pb.depot_cap[:] = 10_000
    pb.truck_cap[:] = 10_000
    pb.upper[:] = 10_000
    rng = np.random.default_rng(4)
    pop = op.initial_population(pb, 10, rng)
    kids = op.make_children_fn(pb, p_cross=0.0, p_gene=0.0, p_series=0.0, n_transfers=0,
                               p_relevel_row=1.0, p_relevel_item=0.0)(pop, np.zeros(10, int), np.zeros(10), rng)
    grid = np.stack([op.level_plan(pb, l) for l in op.LEVEL_GRID])
    ns, ni, _ = pb.shape
    for k in kids:                              # every row must equal a grid-level row
        for s in range(ns):
            for i in range(ni):
                assert any((k[s, i] == g[s, i]).all() for g in grid)


def test_transfer_keeps_total_before_repair():
    pb, _ = small_problem()
    pb.depot_cap[:] = 10_000
    pb.truck_cap[:] = 10_000                                         # nothing for repair to cut
    pb.upper[:] = 10_000
    rng = np.random.default_rng(2)
    pop = op.initial_population(pb, 10, rng)
    only_transfer = op.make_children_fn(pb, p_cross=0.0, p_gene=0.0, p_series=0.0, n_transfers=30,
                                        p_relevel_row=0.0, p_relevel_item=0.0)
    kids = only_transfer(pop, np.zeros(10, int), np.zeros(10), rng)
    assert (kids.sum(axis=(1, 2, 3)).max() <= pop.sum(axis=(1, 2, 3)).max())     # totals do not grow
    # with p_cross = 0 each child equals a parent except for moved cases, so per-item-day totals match a parent's
    per_item_day = kids.sum(axis=1)
    ok = [any((per_item_day[k] == p.sum(axis=0)).all() for p in pop) for k in range(10)]
    assert all(ok)


def test_end_to_end_small_beats_simple_plans():
    pb, mu = small_problem()
    ns, ni, nd = pb.shape
    from scipy.stats import poisson

    def draw(seed, n):
        return np.random.default_rng(seed).poisson(np.broadcast_to(mu, (ns, ni, nd)), size=(n, ns, ni, nd)).astype(np.int64)

    scen = lambda gen: draw(100 + gen, 30)
    pop, F, hist = op.optimise(pb, scen, pop_size=40, generations=40, seed=3, verbose=False)
    assert len(hist) == 41 and pop.shape == (40,) + pb.shape
    assert all((x == 0).all() for x in sm.violations(pop, pb).values())
    held = draw(99_999, 400)
    obj_ga = sm.objectives(sm.simulate(pop, held, pb), pb.econ.cvar_alpha)
    base = np.stack([sm.repair(op.level_plan(pb, l), pb) for l in (0.25, 0.5, 0.75, 0.9)])
    obj_b = sm.objectives(sm.simulate(base, held, pb), pb.econ.cvar_alpha)
    assert (-obj_ga[:, 0]).max() >= (-obj_b[:, 0]).max() * 0.99, (obj_ga[:, 0].min(), obj_b[:, 0].min())
    # same seed -> identical result
    pop2, F2, _ = op.optimise(pb, scen, pop_size=40, generations=40, seed=3, verbose=False)
    assert (pop2 == pop).all()


TESTS = [test_non_dominated_sort, test_crowding_distance, test_select_survivors_and_tournament,
         test_nsga2_on_toy_problem, test_hypervolume, test_level_plan_and_initial_population,
         test_children_are_legal_and_mixed, test_relevel_mutation_jumps_to_quantile_plans,
         test_transfer_keeps_total_before_repair,
         test_end_to_end_small_beats_simple_plans]

if __name__ == "__main__":
    for t in TESTS:
        t()
        print(f"PASS  {t.__name__}")
    print(f"\nAll {len(TESTS)} optimiser checks passed.")