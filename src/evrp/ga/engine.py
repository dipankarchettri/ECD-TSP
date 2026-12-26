"""GA engine — main loop from docs/04 sec 4.8.

Termination: wall-clock budget (primary) and stall count (secondary).
Optional seed population for warm-start (M11).

Milestone 6 features: local search, biased fitness (BPD), adaptive penalties,
two sub-populations (feasible/infeasible), relaxed Split mode.
"""

from __future__ import annotations

import hashlib
import math
import time

import numpy as np

from evrp.config import GAConfig
from evrp.domain.entities import Instance, Vehicle
from evrp.domain.solution import CostBreakdown
from evrp.ga.chromosome import Chromosome
from evrp.ga.fleet import absorb, min_fleet, reduce_fleet, ruin_recreate
from evrp.ga.local_search import SearchSpace, local_search, neighbour_array
from evrp.ga.neighbourhood import build_nn_lists
from evrp.ga.population import (
    BiasedFitnessPopulation,
    Individual,
    distinct_decoded_solutions,
    mean_pairwise_bpd,
)
from evrp.model.energy import EnergyModel
from evrp.optimise.evaluator import (
    FEASIBILITY_TOL,
    EvaluationCache,
    EvaluationResult,
    Tier,
    _evaluate_route_tier,
)
from evrp.optimise.kernel import (
    Problem,
    Work,
    build_problem,
    routes_for,
    split_capped_kernel,
    split_kernel,
)
from evrp.optimise.split import prins_split


def _rng(seed: int, stream: str, index: int = 0) -> np.random.Generator:
    payload = f"{seed}:{stream}:{index}".encode()
    digest = hashlib.sha256(payload).hexdigest()
    return np.random.default_rng(int(digest[:16], 16))


def _unservable() -> EvaluationResult:
    """Graded stand-in for a tour Split could not decode at all."""
    return EvaluationResult(
        cost=CostBreakdown(distance=1e9, time=1e9, penalty_tw=1e9),
        feasible=False, soc_arrival=[], violations={"time_window": 1e9},
        charge_kwh={},
    )


def _evaluate_routes(
    routes: list[list[int]],
    instance: Instance,
    vehicle: Vehicle,
    energy_model: EnergyModel | None,
    omega_cap: float,
    omega_tw: float,
    omega_soc: float,
    tier: Tier = Tier.T0_GREEDY,
    cache: EvaluationCache | None = None,
    penalty_unserved: float = 0.0,
) -> EvaluationResult:
    """Cost and feasibility of a set of routes at one cascade tier."""
    if not routes and not penalty_unserved:
        return _unservable()
    station_map = {s.id: s for s in instance.stations}
    parts = [
        _evaluate_route_tier(
            route, instance, vehicle, energy_model, station_map,
            tier, cache, omega_cap, omega_tw, omega_soc,
        )
        for route in routes
    ]
    # Feasibility is judged from the raw violations, not `result.feasible`:
    # at T1/T2 that only says the (elastic) LP solved.
    totals = {
        k: sum(r.violations[k] for r in parts)
        for k in ("time_window", "capacity", "soc")
    }
    return EvaluationResult(
        cost=CostBreakdown(
            distance=sum(r.cost.distance for r in parts),
            energy=sum(r.cost.energy for r in parts),
            time=sum(r.cost.time for r in parts),
            battery=sum(r.cost.battery for r in parts),
            penalty_tw=omega_tw * totals["time_window"],
            penalty_capacity=omega_cap * totals["capacity"],
            penalty_soc=omega_soc * totals["soc"],
            penalty_unserved=penalty_unserved,
        ),
        feasible=all(v <= FEASIBILITY_TOL for v in totals.values()),
        soc_arrival=[], violations=totals, charge_kwh={},
    )


def _evaluate_chromosome(
    chrom: Chromosome,
    instance: Instance,
    vehicle: Vehicle,
    energy_model: EnergyModel | None,
    stations: dict[int, object],
    omega_cap: float = 1.0,
    omega_tw: float = 1.0,
    omega_soc: float = 1.0,
    relaxed: bool = False,
    tier: Tier = Tier.T0_GREEDY,
    cache: EvaluationCache | None = None,
    use_dual_guided_repair: bool = False,
    c_vehicle: float = 1000.0,
    problem: Problem | None = None,
    work: Work | None = None,
    max_vehicles: int | None = None,
    unserved_penalty: float = 10_000.0,
) -> tuple[EvaluationResult, list[list[int]]]:
    """Split a chromosome and evaluate its routes. Returns (result, routes).

    Split always works at T0; `tier` only refines the cost of the routes it
    chose (.claude/rules/optimiser.md). relaxed admits late service at
    omega_tw per unit; load and charge stay hard limits.
    """
    routes, _ = prins_split(
        chrom.genes, instance, energy_model, vehicle, stations,
        relaxed=relaxed and omega_tw > 0.0, omega_tw=omega_tw,
        use_dual_guided_repair=use_dual_guided_repair, c_vehicle=c_vehicle,
        problem=problem, work=work,
        max_vehicles=max_vehicles, unserved_penalty=unserved_penalty,
    )
    n_out = len(chrom.genes) - len(_served(routes, instance))
    return _evaluate_routes(
        routes, instance, vehicle, energy_model,
        omega_cap, omega_tw, omega_soc, tier, cache,
        0.0 if max_vehicles is None else unserved_penalty * n_out,
    ), routes


def _served(routes: list[list[int]], instance: Instance) -> set[int]:
    n = len(instance.customers)
    return {c for r in routes for c in r if 0 < c <= n}


def _better(a: Individual, b: Individual) -> bool:
    """A feasible plan always beats an infeasible one, whatever its cost."""
    if a.feasible != b.feasible:
        return a.feasible
    return a.cost < b.cost


def run_ga(
    instance: Instance,
    vehicle: Vehicle,
    energy_model: EnergyModel | None,
    stations: dict[int, object],
    config: GAConfig,
    seed: int = 42,
    seed_population: list[Chromosome] | None = None,
) -> tuple[list[list[int]], float, int, int, dict]:
    """Run the GA. See docs/04 sec 4.8.

    Returns (best_routes, best_cost, generations, n_evaluations, diagnostics).
    diagnostics["feasible"] says whether best_routes meets every constraint
    and diagnostics["unserved"] lists customers a fleet cap left out; the rest
    describes the run (local-search share, diversity, penalties).
    """
    n_customers = len(instance.customers)
    if n_customers == 0:
        return [], 0.0, 0, 0, {"feasible": True, "unserved": []}
    if config.cascade_tier not in ("t0", "t1", "t2"):
        raise ValueError(f"unknown cascade_tier: {config.cascade_tier!r}")
    tier_name = config.cascade_tier
    mu, lam = config.population_size, config.offspring_per_generation
    relaxed = config.use_subpops_and_adaptive
    omega = {
        "omega_cap": config.omega_cap,
        "omega_tw": config.omega_tw,
        "omega_soc": config.omega_soc,
    }

    # Built once per run: they depend on the instance and objective only.
    problem = build_problem(
        instance, vehicle, energy_model, config.c_vehicle, config.objective,
    )
    nn_lists = build_nn_lists(
        instance.distance_m, list(range(1, n_customers + 1)),
        gamma=config.ls_neighbours,
    )
    space = SearchSpace(problem, neighbour_array(nn_lists, n_customers))
    # Cascade (docs/02 sec 2.4): T0 for everyone; T1 for the best 20% of each
    # generation's offspring; T2 for the elites every t2_interval generations
    # and the final solution. LP results are memoised by route.
    cache = EvaluationCache() if tier_name != "t0" else None

    _compile_kernels(space)

    pop = BiasedFitnessPopulation(max_size=mu + lam)
    everyone = {c.id for c in instance.customers}
    n_evaluations = 0
    t_ls_total = 0.0
    t_start = time.perf_counter()

    def elapsed() -> float:
        return time.perf_counter() - t_start

    def customer_seqs(ind: Individual) -> list[list[int]]:
        return [[c for c in r if c in everyone] for r in ind.routes]

    def decode(chrom: Chromosome, late_allowed: bool) -> Individual:
        nonlocal n_evaluations
        n_evaluations += 1
        evaluation, routes = _evaluate_chromosome(
            chrom, instance, vehicle, energy_model, stations, **omega,
            relaxed=late_allowed,
            use_dual_guided_repair=config.use_dual_guided_repair,
            problem=problem, work=space.work, max_vehicles=config.max_vehicles,
            unserved_penalty=config.unserved_penalty,
        )
        return Individual(chrom, evaluation, len(routes), config, routes=routes)

    def improve(
        seqs: list[list[int]], rng_ls: np.random.Generator,
    ) -> Individual | None:
        """Local search over customer sequences, as a new individual."""
        nonlocal n_evaluations, t_ls_total
        t0 = time.perf_counter()
        seqs, _ = local_search(seqs, space, rng_ls, config.ls_max_evals)
        left = sorted(everyone.difference(*seqs))
        if left:  # local search may have made room
            seqs, left = absorb(seqs, left, space, rng_ls, config.ls_max_evals)
        seqs = _by_angle(seqs, instance)
        routes = routes_for(problem, space.work, seqs)
        t_ls_total += time.perf_counter() - t0
        n_evaluations += 1
        if not routes or None in routes:
            return None
        return Individual(
            Chromosome([c for s in seqs for c in s] + left),
            _evaluate_routes(
                routes, instance, vehicle, energy_model, **omega,
                penalty_unserved=config.unserved_penalty * len(left),
            ),
            len(routes), config, routes=routes,
        )

    def make_individual(chrom: Chromosome, rng_ls: np.random.Generator) -> Individual:
        """Decode, optionally improve, and evaluate one chromosome."""
        plain = decode(chrom, relaxed)
        if not config.use_local_search or rng_ls.random() >= config.p_ls:
            return plain
        if not plain.feasible and relaxed:
            # Local search works on feasible plans only, so a late plan is
            # repaired by decoding its tour strictly.
            plain = decode(chrom, False)
        if not plain.feasible or not plain.routes:
            return plain
        # Judged by the evaluator, not by local search's own total.
        better = improve(plain.routes, rng_ls)
        return plain if better is None or _better(plain, better) else better

    def refine(ind: Individual, tier: Tier) -> None:
        nonlocal n_evaluations
        ind.evaluation = _evaluate_routes(
            ind.routes, instance, vehicle, energy_model, **omega,
            tier=tier, cache=cache,
            penalty_unserved=ind.evaluation.cost.penalty_unserved,
        )
        n_evaluations += 1

    n_seeds = len(seed_population) if seed_population else 0
    nn_count = int(round(mu * config.nn_seed_fraction))
    for i in range(mu):
        if len(pop) and elapsed() >= config.budget_seconds:
            break
        if i < n_seeds:
            chrom = seed_population[i].copy()
        elif i < nn_count:
            chrom = Chromosome.nearest_neighbour(
                instance, vehicle, energy_model, _rng(seed, "nn_init", i),
                start_customer=(i % n_customers) + 1,
            )
        else:
            chrom = Chromosome.random(n_customers, _rng(seed, "init", i))
        pop.insert(make_individual(chrom, _rng(seed, "init_ls", i)))
    if config.use_biased_fitness:
        pop.recompute_biased_fitness(config.n_elite, config.n_close)

    best = pop.best
    print(
        f"  [gen   0] best={best.cost:.2f} veh={best.n_vehicles} "
        f"pop_size={len(pop)}"
    )
    feasible_fractions: list[float] = []
    omega_tw_trajectory: list[float] = []
    pool_feasible_sizes: list[int] = []
    pool_infeasible_sizes: list[int] = []
    adapt_events: list[dict] = []
    diversity_snapshots: list[dict] = []
    convergence: list[tuple[float, float]] = [(elapsed(), best.cost)]

    generation = 0
    stalled = 0
    # Overlapping generations by default: a child can be a parent at once.
    # Refinement and survivor selection need the generation as a whole.
    batched = tier_name != "t0" or config.use_biased_fitness
    while generation < config.max_generations and elapsed() < config.budget_seconds:
        batch: list[Individual] = []
        for k in range(lam):
            if elapsed() >= config.budget_seconds:
                break
            index = generation * lam + k
            parent_a = pop.tournament_select_mixed(
                config.tournament_size, _rng(seed, "select_a", index))
            rng_ruin = _rng(seed, "ruin", index)
            if (
                config.use_local_search and parent_a.feasible and parent_a.routes
                and rng_ruin.random() < config.p_ruin
            ):
                seqs = ruin_recreate(
                    customer_seqs(parent_a), space, rng_ruin,
                    config.ruin_max_customers, config.ruin_max_evals)
                ind = improve(seqs, rng_ruin) if seqs else None
                if ind is not None:
                    batch.append(ind) if batched else pop.insert(ind)
                continue
            parent_b = pop.tournament_select_mixed(
                config.tournament_size, _rng(seed, "select_b", index))
            rng_cross = _rng(seed, "crossover", index)
            # One customer leaves nothing to cross over: reachable when a
            # scoped re-plan has a single stop left.
            if n_customers >= 2 and rng_cross.random() < config.crossover_rate:
                child = order_crossover(
                    parent_a.chromosome, parent_b.chromosome, rng_cross)
            else:
                child = parent_a.chromosome.copy()
            same = child.genes in (
                parent_a.chromosome.genes, parent_b.chromosome.genes)
            child = mutate(
                child, 1.0 if same else config.p_mutation,
                _rng(seed, "mutation", index),
            )
            ind = make_individual(child, _rng(seed, "local_search", index))
            if batched:
                batch.append(ind)
            else:
                pop.insert(ind)

        if config.fleet_reduction_evals > 0 and pop.feasible:
            rng = _rng(seed, "fleet", generation)
            fewest = min(i.n_vehicles for i in pop.feasible)
            donors = [i for i in pop.feasible if i.n_vehicles == fewest]
            donor = donors[int(rng.integers(len(donors)))]
            smaller = fewest > min_fleet(space) and reduce_fleet(
                customer_seqs(donor), space, rng, config.fleet_reduction_evals,
            )
            ind = improve(smaller, rng) if smaller else None
            if ind is not None:
                batch.append(ind) if batched else pop.insert(ind)

        if tier_name != "t0" and batch:
            batch.sort(key=lambda i: i.cost)
            for ind in batch[: max(1, -(-len(batch) // 5))]:
                refine(ind, Tier.T1_LINEAR_LP)
        for ind in batch:
            pop.insert(ind, evict=not config.use_biased_fitness)
        if (
            tier_name == "t2" and generation % config.t2_interval == 0
            and pop.feasible
        ):
            for ind in pop.feasible[: config.n_elite]:
                refine(ind, Tier.T2_SOS2_MILP)
            pop.feasible.sort(key=lambda i: i.cost)
        if config.use_biased_fitness:
            pop.select_survivors(mu, config.n_elite, config.n_close)
        generation += 1

        if generation in (25, 50, 100):
            diversity_snapshots.append(_diversity(pop, generation))
        if relaxed and generation % config.penalty_adapt_interval == 0:
            _adapt_penalties(omega, pop.feasible_fraction, config, generation,
                             adapt_events)
        if generation % 100 == 0:
            ff = pop.feasible_fraction
            feasible_fractions.append(ff)
            omega_tw_trajectory.append(omega["omega_tw"])
            pool_feasible_sizes.append(len(pop.feasible))
            pool_infeasible_sizes.append(len(pop.infeasible))
            print(
                f"  [gen {generation:4d}] best={pop.best.cost:.2f} "
                f"veh={pop.best.n_vehicles} ff={ff:.2f} "
                f"omega_tw={omega['omega_tw']:.1f} "
                f"ls_share={t_ls_total / elapsed():.2f}"
            )

        if _better(pop.best, best):
            best = pop.best
            stalled = 0
            convergence.append((elapsed(), best.cost))
        else:
            stalled += 1
        if stalled >= config.restart_threshold:
            elites = (pop.feasible or pop.infeasible)[: config.elite_count]
            pop = BiasedFitnessPopulation(max_size=mu + lam)
            for ind in elites:
                pop.insert(ind)
            for i in range(mu - len(elites)):
                if elapsed() >= config.budget_seconds:
                    break
                rng = _rng(seed, "restart_perturb", generation * mu + i)
                child = mutate(elites[i % len(elites)].chromosome, 1.0, rng)
                pop.insert(make_individual(mutate(child, 1.0, rng), rng))
            if config.use_biased_fitness:
                pop.recompute_biased_fitness(config.n_elite, config.n_close)
            stalled = 0

    if not best.feasible:
        # Penalties too low to push lateness out: prefer a punctual decode.
        strict = decode(best.chromosome, False)
        best = strict if strict.feasible else best
    if tier_name != "t0" and best.routes:
        # The reported number gets the deepest enabled tier.
        refine(best, Tier.T2_SOS2_MILP if tier_name == "t2" else Tier.T1_LINEAR_LP)

    diversity_snapshots.append(_diversity(pop, generation))
    wall = elapsed()
    diagnostics = {
        "feasible": best.feasible,
        "unserved": sorted(everyone - _served(best.routes, instance)),
        "cost_breakdown": best.evaluation.cost,
        "convergence": convergence,
        "ls_time_share": t_ls_total / wall if wall > 0 else 0.0,
        "t_ls_total": t_ls_total,
        "wall_time": wall,
        "feasible_fractions": feasible_fractions,
        "omega_tw_trajectory": omega_tw_trajectory,
        "pool_feasible_sizes": pool_feasible_sizes,
        "pool_infeasible_sizes": pool_infeasible_sizes,
        "adapt_events": adapt_events,
        "diversity_snapshots": diversity_snapshots,
        **{f"{k}_final": v for k, v in omega.items()},
    }
    return best.routes, best.cost, generation, n_evaluations, diagnostics


_compiled = False


def _compile_kernels(space: SearchSpace) -> None:
    """Load (or build) the compiled code before the clock starts, once per
    process, so that a short budget is spent on searching."""
    global _compiled
    if _compiled:
        return
    p, one = space.problem, np.array([1], np.int64)
    split_kernel(p, space.work, one, False, 0.0)
    split_capped_kernel(p, space.work, one, False, 0.0, 1, 1.0)
    rng = np.random.default_rng(0)
    seqs, _ = local_search([[0, 1, 0]], space, rng, 1)
    routes_for(p, space.work, seqs)
    absorb(seqs, [min(2, p.n_customers)], space, rng, 1)
    _compiled = True


def _by_angle(seqs: list[list[int]], instance: Instance) -> list[list[int]]:
    """Order routes by the angle of their centre around the depot, so that
    neighbouring routes sit next to each other in the giant tour and order
    crossover passes on whole regions (Vidal et al. 2012)."""
    depot = instance.depot.coords

    def angle(seq: list[int]) -> float:
        at = [instance.customers_by_id(c).coords for c in seq]
        return math.atan2(
            sum(c.lat for c in at) / len(at) - depot.lat,
            sum(c.lon for c in at) / len(at) - depot.lon,
        )

    return sorted(seqs, key=angle)


def _diversity(pop: BiasedFitnessPopulation, generation: int) -> dict:
    members = list(pop)
    return dict(
        gen=generation,
        unique=len({tuple(i.chromosome.genes) for i in members}),
        mean_bpd=mean_pairwise_bpd(members),
        distinct_decoded=distinct_decoded_solutions(members),
    )


def _adapt_penalties(
    omega: dict[str, float], ff: float, config: GAConfig, generation: int,
    log: list[dict],
) -> None:
    """Steer the feasible share towards its target (docs/04 sec 4.6)."""
    if abs(ff - config.target_feasible_frac) <= 0.05:
        return
    up = ff < config.target_feasible_frac
    old = omega["omega_tw"]
    for k in omega:
        scaled = omega[k] * 1.2 if up else omega[k] / 1.2
        omega[k] = min(config.omega_max, max(config.omega_min, scaled))
    log.append(dict(gen=generation, ff=ff, old=old, new=omega["omega_tw"],
                    direction="up" if up else "down"))


# Imported last to avoid a cycle: operators -> chromosome -> ... -> engine
from evrp.ga.operators import mutate, order_crossover  # noqa: E402

__all__ = ["run_ga"]
