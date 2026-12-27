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


def test_pure_population_and_run():
    pb, mu = small_problem()
    ns, ni, nd = pb.shape
    pop = op.random_population(pb, 30, np.random.default_rng(0))
    assert pop.shape == (30,) + pb.shape and (pop >= 0).all() and (pop <= pb.upper[None]).all()
    assert all((x == 0).all() for x in sm.violations(pop, pb).values())
    # random means random: plans differ from each other and from any quantile plan
    assert len({p.tobytes() for p in pop}) == 30
    assert not any((p == op.level_plan(pb, l)).all() for p in pop for l in op.LEVEL_GRID)

    def scen(gen):
        return np.random.default_rng(100 + gen).poisson(np.broadcast_to(mu, (ns, ni, nd)),
                                                         size=(30, ns, ni, nd)).astype(np.int64)

    out, F, hist = op.optimise(pb, scen, pop_size=20, generations=12, seed=1, verbose=False, pure=True)
    assert out.shape == (20,) + pb.shape and all((x == 0).all() for x in sm.violations(out, pb).values())
    assert -F[:, 0].min() > hist["best_profit"].iloc[0] - 1e-9          # it improves (or at least never loses) profit
    assert hist["best_profit"].iloc[-1] >= hist["best_profit"].iloc[0]


def test_simulated_annealing():
    pb, mu = small_problem()
    ns, ni, nd = pb.shape

    def scen(gen):
        return np.random.default_rng(300 + gen).poisson(np.broadcast_to(mu, (ns, ni, nd)),
                                                         size=(30, ns, ni, nd)).astype(np.int64)

    plans, F = op.simulated_annealing(pb, scen, n_chains=20, steps=30, seed=2)
    assert plans.shape == (20,) + pb.shape and F.shape == (20, 3)
    assert all((x == 0).all() for x in sm.violations(plans, pb).values())
    start = op.initial_population(pb, 20, np.random.default_rng(2))
    assert (plans != start).any()                                     # the chains moved
    held = np.random.default_rng(5).poisson(np.broadcast_to(mu, (ns, ni, nd)), size=(300, ns, ni, nd)).astype(np.int64)
    f_end = sm.objectives(sm.simulate(plans, held, pb), pb.econ.cvar_alpha)
    f_start = sm.objectives(sm.simulate(start, held, pb), pb.econ.cvar_alpha)
    assert (-f_end[:, 0]).max() >= (-f_start[:, 0]).max() * 0.97       # never much worse than where it began
    plans2, _ = op.simulated_annealing(pb, scen, n_chains=20, steps=30, seed=2)
    assert (plans2 == plans).all()                                    # same seed, same result


def test_simulated_annealing_improved():
    pb, mu = small_problem()
    ns, ni, nd = pb.shape

    def scen(gen):
        return np.random.default_rng(300 + gen).poisson(np.broadcast_to(mu, (ns, ni, nd)),
                                                         size=(30, ns, ni, nd)).astype(np.int64)

    kw = dict(n_chains=20, steps=30, seed=2, t_start=0.005, t_end=0.0001, keep_best=True)
    plans, F = op.simulated_annealing(pb, scen, **kw)
    assert 1 <= len(plans) <= 20 and F.shape == (len(plans), 3)
    assert all((x == 0).all() for x in sm.violations(plans, pb).values())
    # the archive never loses the best plan it has seen: its best profit is at least that of the starting plans
    F0 = sm.objectives(sm.simulate(op.initial_population(pb, 20, np.random.default_rng(2)), scen(0), pb),
                       pb.econ.cvar_alpha)
    assert (-F[:, 0]).max() >= (-F0[:, 0]).max() - 1e-9
    assert (op.non_dominated_sort(F) == 0).any()
    plain, _ = op.simulated_annealing(pb, scen, n_chains=20, steps=30, seed=2)
    assert plain.shape[0] == 20                                              # the original version is unchanged
    plans2, _ = op.simulated_annealing(pb, scen, **kw)
    assert (plans2 == plans).all()


def test_lower_levels_variant():
    pb, mu = small_problem()
    ns, ni, nd = pb.shape
    pop = op.initial_population(pb, 20, np.random.default_rng(0), op.LOW_SEED_LEVELS, (0.1, 0.85))
    assert pop.shape == (20,) + pb.shape and all((x == 0).all() for x in sm.violations(pop, pb).values())
    default = op.initial_population(pb, 20, np.random.default_rng(0))
    assert pop.sum() <= default.sum() * 1.0001                          # extra low plans: never more stock overall

    def scen(gen):
        return np.random.default_rng(500 + gen).poisson(np.broadcast_to(mu, (ns, ni, nd)),
                                                         size=(30, ns, ni, nd)).astype(np.int64)

    out, F, _ = op.optimise(pb, scen, pop_size=20, generations=8, seed=4, verbose=False, low_levels=True)
    assert all((x == 0).all() for x in sm.violations(out, pb).values())
    again, _, _ = op.optimise(pb, scen, pop_size=20, generations=8, seed=4, verbose=False, low_levels=True)
    assert (again == out).all()
    base, _, _ = op.optimise(pb, scen, pop_size=20, generations=8, seed=4, verbose=False)
    assert base.shape == out.shape                                      # the normal GA path still works


def test_extended_ga():
    pb, mu = small_problem()
    ns, ni, nd = pb.shape
    pop = op.initial_population(pb, 20, np.random.default_rng(0))
    F = np.random.default_rng(1).random((20, 3))
    ranks, crowd = op.rank_and_crowd(F)
    make = op.make_children_plus(pb, elite_share=0.25)
    kids = make(pop, ranks, crowd, np.random.default_rng(2))
    assert kids.shape == (20 + 5,) + pb.shape                           # 20 children + 5 elite children
    assert all((x == 0).all() for x in sm.violations(kids, pb).values())
    assert (kids >= 0).all()
    # the "order less" moves only reduce orders: shrink every row of identical parents and the totals must fall
    quiet = op.make_children_plus(pb, p_cross=0.0, p_shrink_row=1.0, p_shrink_item=0.0)
    same = np.broadcast_to(pop[:1], pop.shape).copy()
    out = quiet(same, np.zeros(20, dtype=int), np.zeros(20), np.random.default_rng(3))
    assert (out.reshape(len(out), -1).sum(axis=1) < pop[0].sum() * 0.97).all()
    assert all((x == 0).all() for x in sm.violations(out, pb).values())

    def scen(gen):
        return np.random.default_rng(700 + gen).poisson(np.broadcast_to(mu, (ns, ni, nd)),
                                                         size=(30, ns, ni, nd)).astype(np.int64)

    out, F2, hist = op.optimise(pb, scen, pop_size=20, generations=6, seed=5, verbose=False, plus=True)
    assert out.shape == (20,) + pb.shape and len(hist) == 7
    assert all((x == 0).all() for x in sm.violations(out, pb).values())
    again, _, _ = op.optimise(pb, scen, pop_size=20, generations=6, seed=5, verbose=False, plus=True)
    assert (again == out).all()                                         # deterministic for a seed
    base, _, _ = op.optimise(pb, scen, pop_size=20, generations=6, seed=5, verbose=False)
    assert base.shape == out.shape                                      # the standard GA path is unchanged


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
         test_transfer_keeps_total_before_repair, test_pure_population_and_run, test_simulated_annealing, test_simulated_annealing_improved,
         test_lower_levels_variant,
         test_extended_ga,
         test_end_to_end_small_beats_simple_plans]

if __name__ == "__main__":
    for t in TESTS:
        t()
        print(f"PASS  {t.__name__}")
    print(f"\nAll {len(TESTS)} optimiser checks passed.")