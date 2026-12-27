"""M5 - NSGA-II optimiser (the evolutionary algorithm).

Finds replenishment plans for a 14-day window that trade off three goals at once:
    f1 = -(expected profit)    f2 = expected waste cost    f3 = CVaR of loss (bad-luck risk)

Everything is written from scratch in NumPy (no pymoo), so each step is visible.

CI vocabulary -> this file
--------------------------
 gene          one integer: cases to order for one store x item x day
 chromosome    a whole plan: 10 stores x 40 items x 14 days = 5,600 genes
 population    `pop_size` plans (default 100)
 fitness       the simulator's three objectives on a batch of demand scenarios
 selection     binary tournament: lower non-domination rank wins; tie -> larger crowding distance
 crossover     series-block uniform crossover (a child takes each store-item's 14-day order row from one parent)
 mutation      (a) +-1/2 case nudges, (b) rescale a store-item row, (c) forecast-guided RE-LEVEL of a row/item,
               (d) TRANSFER cases between stores
 repair        simulator.repair() after every variation, so every plan is legal
 elitism       parents + children are pooled (2N), then the best N survive (rank, then crowding)
 noisy fitness every generation draws a FRESH batch of scenarios; parents and children are scored on
               the same batch, so the comparison is fair. Final plans are re-scored on a large HELD-OUT
               batch (different seed) and replayed on what really happened.

Run from the project root (after simulator.py works):
    python src/optimiser.py                       # ~5-10 min, window 0
    python src/optimiser.py --gens 20 --pop 40    # quick trial
"""
import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import forecaster as fc
import scenarios as sc
import simulator as sm

RESULTS_DIR = Path("results")
HELD_OUT_BASE = 10_000_000          # held-out scenario seeds never overlap training seeds (seed*10_000 + gen)


# ----------------------------------------------------------------------------
# NSGA-II building blocks (problem independent)
# ----------------------------------------------------------------------------
def non_dominated_sort(F):
    """Rank every row of F (n, m), all objectives minimised. Rank 0 = Pareto front (best)."""
    F = np.asarray(F, float)
    n = len(F)
    le = (F[:, None, :] <= F[None, :, :]).all(axis=2)
    lt = (F[:, None, :] < F[None, :, :]).any(axis=2)
    dom = le & lt                                   # dom[i, j]: i dominates j
    count = dom.sum(axis=0)                         # how many dominate j
    ranks = np.full(n, -1)
    current = np.where(count == 0)[0]
    r = 0
    while len(current):
        ranks[current] = r
        count = count - dom[current].sum(axis=0)
        count[ranks >= 0] = -1
        current = np.where(count == 0)[0]
        r += 1
    return ranks


def crowding_distance(F):
    """Crowding distance of the rows of F (one front): big = lonely = worth keeping for diversity."""
    F = np.asarray(F, float)
    n, m = F.shape
    d = np.zeros(n)
    if n <= 2:
        return np.full(n, np.inf)
    for k in range(m):
        order = np.argsort(F[:, k], kind="stable")
        span = F[order[-1], k] - F[order[0], k]
        d[order[0]] = d[order[-1]] = np.inf
        if span <= 0:
            continue
        d[order[1:-1]] += (F[order[2:], k] - F[order[:-2], k]) / span
    return d


def rank_and_crowd(F):
    ranks = non_dominated_sort(F)
    crowd = np.zeros(len(F))
    for r in np.unique(ranks):
        idx = np.where(ranks == r)[0]
        crowd[idx] = crowding_distance(F[idx])
    return ranks, crowd


def select_survivors(F, n):
    """Indices of the n best rows: whole fronts in rank order, the last front trimmed by crowding."""
    ranks, crowd = rank_and_crowd(F)
    order = np.lexsort((-crowd, ranks))             # rank ascending, then crowding descending
    return order[:n]


def tournament(ranks, crowd, n, rng):
    """Binary tournament: pick two at random; lower rank wins, ties go to larger crowding distance."""
    a = rng.integers(0, len(ranks), n)
    b = rng.integers(0, len(ranks), n)
    a_wins = (ranks[a] < ranks[b]) | ((ranks[a] == ranks[b]) & (crowd[a] >= crowd[b]))
    return np.where(a_wins, a, b)


def nsga2(pop, evaluate, make_children, generations, rng, callback=None):
    """Generic NSGA-II loop.

    evaluate(pop, gen) -> (n, m) objectives (called on parents+children TOGETHER each generation).
    make_children(pop, ranks, crowd, rng) -> children (same count as pop).
    """
    pop_size = len(pop)
    F = evaluate(pop, 0)
    ranks, crowd = rank_and_crowd(F)
    if callback:
        callback(0, pop, F)
    for g in range(1, generations + 1):
        children = make_children(pop, ranks, crowd, rng)
        both = np.concatenate([pop, children])
        Fb = evaluate(both, g)
        keep = select_survivors(Fb, pop_size)
        pop, F = both[keep], Fb[keep]
        ranks, crowd = rank_and_crowd(F)
        if callback:
            callback(g, pop, F)
    return pop, F


def hypervolume(F, lo, ref, n_samples=40_000, seed=0):
    """Monte-Carlo hypervolume: share of the box [lo, ref] dominated by F, times the box volume.

    Bigger is better. Use the SAME lo/ref when comparing runs.
    """
    F = np.asarray(F, float)
    lo, ref = np.asarray(lo, float), np.asarray(ref, float)
    rng = np.random.default_rng(seed)
    pts = lo + rng.random((n_samples, len(lo))) * (ref - lo)
    hit = np.zeros(n_samples, bool)
    for f in F:
        hit |= (pts >= f).all(axis=1)
    return float(hit.mean() * np.prod(ref - lo))


# ----------------------------------------------------------------------------
# Problem-specific parts: initial plans and variation operators
# ----------------------------------------------------------------------------
def level_plan(pb, level):
    """Order the forecast quantile `level` (scalar, or array broadcastable to (ns, ni, 1)), in whole cases."""
    q = pb.q
    pos = np.interp(level, fc.QUANTILES, np.arange(len(fc.QUANTILES)))
    pos = np.broadcast_to(pos, q.shape[:3])
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, q.shape[3] - 1)
    w = pos - lo
    v = (np.take_along_axis(q, lo[..., None], 3)[..., 0] * (1 - w)
         + np.take_along_axis(q, hi[..., None], 3)[..., 0] * w)
    return np.rint(v / pb.econ.case_pack).astype(np.int64)


SEED_LEVELS = (0.25, 0.40, 0.50, 0.60, 0.75, 0.90)
LOW_SEED_LEVELS = (0.10, 0.15, 0.25, 0.40, 0.50, 0.60, 0.75, 0.90)      # the "lower levels" variant adds two low plans


def initial_population(pb, pop_size, rng, seed_levels=SEED_LEVELS, base_range=(0.2, 0.85)):
    """A few classic plans (q25...q90) plus plans around them with random order levels per store-item row."""
    ns, ni, nd = pb.shape
    seeds = [level_plan(pb, l) for l in seed_levels]
    plans = list(seeds[:pop_size])
    while len(plans) < pop_size:
        base = rng.uniform(*base_range)
        lev = np.clip(base + rng.normal(0, 0.10, (ns, ni, 1)), 0.05, 0.95)
        p = level_plan(pb, lev)
        plans.append(p)
    return sm.repair(np.stack(plans), pb)


def random_population(pb, pop_size, rng):
    """Plans with NO forecast information: every gene is a random whole number of cases.

    The range of a gene is set from the capacity limits only (twice the depot supply shared out equally between
    the stores), never from a demand forecast. Repair then makes each plan obey the limits.
    """
    ns, ni, nd = pb.shape
    hi = np.maximum(1, np.rint(2.0 * pb.depot_cap / ns)).astype(np.int64)            # (ni,)
    plans = rng.integers(0, hi[None, None, :, None] + 1, size=(pop_size, ns, ni, nd))
    return sm.repair(plans, pb)


LEVEL_GRID = np.linspace(0.25, 0.90, 14)          # order levels the forecast-guided mutation can jump to
LOW_LEVEL_GRID = np.linspace(0.10, 0.90, 17)      # the "lower levels" variant can also jump to q10 ... q20


def make_mutator(pb, p_gene=0.0005, p_series=0.005, n_transfers=3, p_relevel_row=0.006, p_relevel_item=0.02,
                 levels=None):
    """Returns mutate(child, rng): the four small-change moves followed by repair. Used by the GA and by annealing."""
    ns, ni, nd = pb.shape
    levels = LEVEL_GRID if levels is None else levels
    grid = np.stack([level_plan(pb, l) for l in levels])              # (G, ns, ni, nd)
    G = len(levels)
    si, ii = np.arange(ns)[None, :, None], np.arange(ni)[None, None, :]

    def mutate(child, rng):
        n = len(child)
        # mutation 1: nudge single genes by +-1 or +-2 cases
        hit = rng.random(child.shape) < p_gene
        step = rng.choice([-2, -1, 1, 2], p=[0.15, 0.35, 0.35, 0.15], size=child.shape)
        child = child + hit * step
        # mutation 2: rescale a whole store-item row (order a bit more / less all fortnight)
        sel = rng.random((n, ns, ni, 1)) < p_series
        factor = np.exp(rng.normal(0, 0.25, (n, ns, ni, 1)))
        child = np.where(sel, np.rint(child * factor), child).astype(np.int64)
        # mutation 3: forecast-guided re-level. A store-item row (or one item in every store) jumps to the
        # plan that orders forecast quantile `level`: a big, sensible move instead of a random nudge
        g_row = rng.integers(0, G, (n, ns, ni))
        row_new = grid[g_row, si, ii, :]                                       # (n, ns, ni, nd)
        child = np.where(rng.random((n, ns, ni, 1)) < p_relevel_row, row_new, child)
        g_item = np.broadcast_to(rng.integers(0, G, (n, 1, ni)), (n, ns, ni))
        item_new = grid[g_item, si, ii, :]
        child = np.where(rng.random((n, 1, ni, 1)) < p_relevel_item, item_new, child).astype(np.int64)
        # mutation 4: transfer 1-2 cases of one item on one day from store s1 to store s2
        rows = np.arange(n)
        for _ in range(n_transfers):                 # one at a time, so each move sees the latest stock
            i_idx = rng.integers(0, ni, n)
            t_idx = rng.integers(0, nd, n)
            s1 = rng.integers(0, ns, n)
            s2 = rng.integers(0, ns, n)
            amt = np.minimum(rng.integers(1, 3, n), child[rows, s1, i_idx, t_idx])
            child[rows, s1, i_idx, t_idx] -= amt
            child[rows, s2, i_idx, t_idx] += amt
        return sm.repair(child, pb)

    return mutate


def make_children_fn(pb, p_cross=0.9, p_gene=0.0005, p_series=0.005, n_transfers=3, p_relevel_row=0.006,
                     p_relevel_item=0.02, levels=None):
    ns, ni, nd = pb.shape
    mutate = make_mutator(pb, p_gene, p_series, n_transfers, p_relevel_row, p_relevel_item, levels)

    def make(pop, ranks, crowd, rng):
        n = len(pop)
        a = pop[tournament(ranks, crowd, n, rng)]
        b = pop[tournament(ranks, crowd, n, rng)]
        # crossover: each store-item row (its 14 daily orders) comes whole from one parent
        take_b = (rng.random((n, ns, ni, 1)) < 0.5) & (rng.random((n, 1, 1, 1)) < p_cross)
        child = np.where(take_b, b, a).astype(np.int64)
        return mutate(child, rng)

    return make


# ----------------------------------------------------------------------------
# The extended GA ("GA+"): the same NSGA-II, with changes made after seeing where the standard GA was weak
# ----------------------------------------------------------------------------
P_SHRINK_ROW, P_SHRINK_ITEM = 0.004, 0.01        # extra "order less" moves (reach lower-waste plans); fixed in advance


def make_children_plus(pb, p_cross=0.9, elite_share=0.2, p_shrink_row=P_SHRINK_ROW, p_shrink_item=P_SHRINK_ITEM):
    """Children for the extended GA. Compared with make_children_fn:

    * crossover picks, per child, one of three block types: whole store-item rows (as before), whole items (all
      stores of an item from one parent) or whole stores (all items of a store from one parent);
    * two extra mutations that only order LESS: shrink one row by 5-50%, or shrink one item in every store by 5-40%;
    * extra children made from the current front only (mutation, no crossover): a local-search step around the
      best plans found so far, elite_share * population extra children per generation.
    No starting-plan or forecast information is added.
    """
    ns, ni, nd = pb.shape
    mutate = make_mutator(pb)

    def mutate_plus(child, rng):
        child = mutate(child, rng)                                        # the standard moves, then repair
        n = len(child)
        row_sel = rng.random((n, ns, ni, 1)) < p_shrink_row
        row_f = rng.uniform(0.5, 0.95, (n, ns, ni, 1))
        child = np.where(row_sel, np.floor(child * row_f), child)
        item_sel = rng.random((n, 1, ni, 1)) < p_shrink_item
        item_f = rng.uniform(0.6, 0.95, (n, 1, ni, 1))
        child = np.where(item_sel, np.floor(child * item_f), child)
        return child.astype(np.int64)                                     # shrinking never breaks a limit

    def make(pop, ranks, crowd, rng):
        n = len(pop)
        a = pop[tournament(ranks, crowd, n, rng)]
        b = pop[tournament(ranks, crowd, n, rng)]
        kind = rng.integers(0, 3, n)[:, None, None, None]
        by_row = rng.random((n, ns, ni, 1)) < 0.5
        by_item = np.broadcast_to(rng.random((n, 1, ni, 1)) < 0.5, (n, ns, ni, 1))
        by_store = np.broadcast_to(rng.random((n, ns, 1, 1)) < 0.5, (n, ns, ni, 1))
        take_b = np.where(kind == 0, by_row, np.where(kind == 1, by_item, by_store))
        take_b = take_b & (rng.random((n, 1, 1, 1)) < p_cross)
        children = mutate_plus(np.where(take_b, b, a).astype(np.int64), rng)
        front = np.flatnonzero(ranks == 0)
        n_elite = max(1, int(round(elite_share * n)))
        elite = mutate_plus(pop[rng.choice(front, n_elite)].copy(), rng)
        return np.concatenate([children, elite])

    return make


# ----------------------------------------------------------------------------
# Running the optimiser on one window
# ----------------------------------------------------------------------------
def optimise(pb, scenario_fn, pop_size=100, generations=150, seed=0, verbose=True, on_generation=None, pure=False,
             low_levels=False, plus=False):
    """scenario_fn(gen) -> demand (N, ns, ni, nd): the fresh scenario batch for that generation.

    pure=True: a plain evolutionary algorithm with no forecast help. The population starts from random plans and
    the forecast-guided re-level mutation is switched off. Generic mutations are used more often, because random
    plans are far from good ones (these rates were fixed in advance, not tuned on the test windows).

    low_levels=True: the GA is otherwise unchanged, but its starting plans and its re-level move may also use the
    low order levels q10 to q20 (two extra starting plans, a wider level grid), to reach lower-waste plans.

    plus=True: the extended GA (make_children_plus): three crossover types, order-less mutations and extra children
    from the current front. Starting plans are the standard forecast-built ones.

    on_generation(gen, pop, F), if given, is called after every generation (used to track convergence).
    """
    rng = np.random.default_rng(seed)
    history = []
    t0 = time.time()

    def evaluate(pop, gen):
        res = sm.simulate(pop, scenario_fn(gen), pb)
        return sm.objectives(res, pb.econ.cvar_alpha)

    def callback(gen, pop, F):
        ranks = non_dominated_sort(F)
        front = F[ranks == 0]
        history.append(dict(gen=gen, front_size=len(front), best_profit=-front[:, 0].min(),
                            lowest_waste=front[:, 1].min(), lowest_cvar_loss=front[:, 2].min()))
        if on_generation is not None:
            on_generation(gen, pop, F)
        if verbose and (gen % 10 == 0 or gen == generations):
            print(f"  gen {gen:>4}: front {len(front):>3} plans | best profit {-front[:, 0].min():>10,.0f} | "
                  f"lowest waste {front[:, 1].min():>8,.0f} | {time.time() - t0:5.0f}s")

    if pure:
        pop = random_population(pb, pop_size, rng)
        children = make_children_fn(pb, p_gene=0.01, p_series=0.02, n_transfers=10, p_relevel_row=0.0,
                                    p_relevel_item=0.0)
    elif low_levels:
        pop = initial_population(pb, pop_size, rng, LOW_SEED_LEVELS, (0.1, 0.85))
        children = make_children_fn(pb, levels=LOW_LEVEL_GRID)
    elif plus:
        pop = initial_population(pb, pop_size, rng)
        children = make_children_plus(pb)
    else:
        pop = initial_population(pb, pop_size, rng)
        children = make_children_fn(pb)
    pop, F = nsga2(pop, evaluate, children, generations, rng, callback)
    return pop, F, pd.DataFrame(history)


def simulated_annealing(pb, scenario_fn, n_chains=60, steps=100, seed=0, t_start=0.02, t_end=0.0005,
                        keep_best=False):
    """Parallel simulated annealing for the three goals, matched to the GA's budget and moves.

    * n_chains plans start from the SAME starting plans as the GA (same seed). Each chain has its own random
      weights over the three (rescaled) objectives, so together the chains spread over the trade-off.
    * each step: make a small change with the GA's mutation moves (no crossover, no population); score current
      and candidate on the same fresh scenarios; accept if the weighted score improves, or with probability
      exp(-worse / T) if it does not. T falls from t_start to t_end (fixed in advance, not tuned).
    * evaluations per step = 2 x n_chains, exactly as in one GA generation.
    keep_best=True (the improved version): also keep an archive of the best plans met along the way, as the GA
    does through elitism, and return that archive instead of wherever the chains happen to end. The archive is
    non-dominated and capped at n_chains plans (trimmed by crowding distance). Its scores come from the batch each
    plan was last scored on, so they are noisy; the final judgement still uses unseen scenarios.
    Returns the plans and their objectives.
    """
    rng = np.random.default_rng(seed)
    cur = initial_population(pb, n_chains, rng)

    def score(plans, demand):
        return sm.objectives(sm.simulate(plans, demand, pb), pb.econ.cvar_alpha)

    F0 = score(cur, scenario_fn(0))
    lo, span = F0.min(axis=0), np.maximum(F0.max(axis=0) - F0.min(axis=0), 1e-9)
    weights = rng.dirichlet(np.ones(3), n_chains)                       # one weighting per chain
    mutate = make_mutator(pb)
    scal = lambda F: ((F - lo) / span * weights).sum(axis=1)
    F = F0
    arch, arch_F = cur.copy(), F0.copy()
    for t in range(steps):
        temp = t_start * (t_end / t_start) ** (t / max(steps - 1, 1))
        cand = mutate(cur.copy(), rng)
        both = score(np.concatenate([cur, cand]), scenario_fn(t + 1))   # same scenarios for both
        Fc, Fn = both[:n_chains], both[n_chains:]
        delta = scal(Fn) - scal(Fc)
        accept = (delta <= 0) | (rng.random(n_chains) < np.exp(-np.maximum(delta, 0) / temp))
        cur = np.where(accept[:, None, None, None], cand, cur)
        F = np.where(accept[:, None], Fn, Fc)
        if keep_best and accept.any():                    # only plans that just changed are new to the archive
            pool = np.concatenate([arch, cand[accept]])
            pool_F = np.concatenate([arch_F, Fn[accept]])
            keep = select_survivors(pool_F, n_chains)
            arch, arch_F = pool[keep], pool_F[keep]
    if keep_best:
        return arch, arch_F
    return cur, F


def pareto_subset(F):
    return np.where(non_dominated_sort(F) == 0)[0]


def describe(plans, demand, pb):
    """Held-out summary of plans: mean profit, waste, CVaR, fill rate, waste share."""
    res = sm.simulate(plans, demand, pb)
    obj = sm.objectives(res, pb.econ.cvar_alpha)
    return obj, res


def main(window_index=0, pop_size=100, generations=150, n_scenarios=40, held_out=1000, seed=0):
    data = pd.read_csv(fc.DATA_PATH, parse_dates=["date"])
    forecasts = pd.read_csv(fc.FORECAST_PATH, parse_dates=["date"])
    params = sc.load_params()
    start, window = list(sc.plan_windows(forecasts))[window_index]
    pb = sm.build_problem(window, data)
    ns, ni, nd = pb.shape
    print(f"Window {window_index} starting {start.date()}: {ns * ni * nd} genes, population {pop_size}, "
          f"{generations} generations, {n_scenarios} fresh scenarios per generation")

    def scenario_fn(gen):
        return sc.generate_scenarios(window, params, n_scenarios, seed=seed * 10_000 + gen).demand

    pop, F, hist = optimise(pb, scenario_fn, pop_size, generations, seed)

    # ---- honest re-scoring on scenarios the optimiser never saw ----
    demand_h = sc.generate_scenarios(window, params, held_out, seed=HELD_OUT_BASE + seed).demand
    obj_h, res_h = describe(pop, demand_h, pb)
    keep = pareto_subset(obj_h)
    front, plans = obj_h[keep], pop[keep]
    order = np.argsort(front[:, 0])
    front, plans, keep = front[order], plans[order], keep[order]
    rep = sm.replay(plans, pb)

    names = ["q25", "q50", "q75", "q90"]
    base_plans = np.stack([sm.repair(level_plan(pb, l), pb) for l in (0.25, 0.50, 0.75, 0.90)])
    obj_b, res_b = describe(base_plans, demand_h, pb)
    rep_b = sm.replay(base_plans, pb)

    def row(name, o, r, i, real_profit, real_waste):
        return {"plan": name, "exp_profit": -o[i, 0], "exp_waste_cost": o[i, 1], "cvar_loss": o[i, 2],
                "fill_rate": r["fill_rate"][i].mean(),
                "waste_share": (r["waste_units"][i] / np.maximum(r["ordered_units"][i], 1)).mean(),
                "real_profit": real_profit, "real_waste_cost": real_waste}

    norm = (front - front.min(axis=0)) / np.maximum(np.ptp(front, axis=0), 1e-9)
    picks = {"GA max profit": int(np.argmin(front[:, 0])), "GA min waste": int(np.argmin(front[:, 1])),
             "GA min risk (CVaR)": int(np.argmin(front[:, 2])),
             "GA balanced": int(np.argmin(np.linalg.norm(norm, axis=1)))}
    rows = [row(n, obj_b, res_b, i, rep_b["profit"][i, 0], rep_b["waste_cost"][i, 0]) for i, n in enumerate(names)]
    rows += [row(n, obj_h, res_h, keep[j], rep["profit"][j, 0], rep["waste_cost"][j, 0]) for n, j in picks.items()]
    table = pd.DataFrame(rows).set_index("plan")
    with pd.option_context("display.width", 220, "display.float_format", "{:,.3f}".format):
        print(f"\nHeld-out comparison ({held_out} unseen scenarios; 'real' = replay of what actually happened):")
        print(table)

    dominated = [bool(((front <= obj_b[i]).all(axis=1) & (front < obj_b[i]).any(axis=1)).any()) for i in range(len(names))]
    print("\nIs each baseline dominated by at least one GA plan (better or equal on all 3 objectives)?")
    for n, d in zip(names, dominated):
        print(f"  {n}: {'yes' if d else 'no'}")
    print(f"Pareto front on held-out scenarios: {len(front)} plans")

    # ---- save ----
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    tag = f"w{window_index}_s{seed}"
    pd.DataFrame({"exp_profit": -front[:, 0], "exp_waste_cost": front[:, 1], "cvar_loss": front[:, 2],
                  "real_profit": rep["profit"][:, 0], "real_waste_cost": rep["waste_cost"][:, 0]}
                 ).to_csv(RESULTS_DIR / f"pareto_{tag}.csv", index=False)
    table.to_csv(RESULTS_DIR / f"optimiser_summary_{tag}.csv")
    hist.to_csv(RESULTS_DIR / f"optimiser_history_{tag}.csv", index=False)
    np.savez_compressed(RESULTS_DIR / f"pareto_plans_{tag}.npz", plans=plans, front=front)

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    s = ax[0].scatter(front[:, 1], -front[:, 0], c=-front[:, 2], cmap="viridis", s=28)
    ax[0].scatter(obj_b[:, 1], -obj_b[:, 0], marker="x", color="red", s=60, label="simple quantile plans")
    for i, n in enumerate(names):
        ax[0].annotate(n, (obj_b[i, 1], -obj_b[i, 0]), textcoords="offset points", xytext=(5, 4))
    ax[0].set_xlabel("expected waste cost (lower is better)")
    ax[0].set_ylabel("expected profit (higher is better)")
    ax[0].set_title("Held-out Pareto front (colour = profit in the worst 10%)")
    ax[0].legend()
    fig.colorbar(s, ax=ax[0])
    ax[1].plot(hist["gen"], hist["best_profit"], label="best profit on front")
    ax[1].set_xlabel("generation")
    ax[1].set_ylabel("best expected profit (batch of that generation)")
    ax[1].set_title("Convergence (batches change each generation, so it is noisy)")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / f"optimiser_{tag}.png", dpi=130)
    plt.close(fig)
    print(f"\nSaved results/pareto_{tag}.csv, optimiser_summary_{tag}.csv, optimiser_history_{tag}.csv, "
          f"pareto_plans_{tag}.npz and optimiser_{tag}.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--window", type=int, default=0)
    parser.add_argument("--pop", type=int, default=100)
    parser.add_argument("--gens", type=int, default=150)
    parser.add_argument("--scenarios", type=int, default=40, help="fresh scenarios per generation")
    parser.add_argument("--heldout", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    a = parser.parse_args()
    main(a.window, a.pop, a.gens, a.scenarios, a.heldout, a.seed)