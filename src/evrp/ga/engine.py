"""GA engine — main loop from docs/04 sec 4.8.

Termination: wall-clock budget (primary) and stall count (secondary).
Optional seed population for warm-start (M11).

Milestone 6 features: local search, biased fitness (BPD), adaptive penalties,
two sub-populations (feasible/infeasible), relaxed Split mode.
"""

from __future__ import annotations

import hashlib
import time

import numpy as np

from evrp.config import GAConfig
from evrp.domain.entities import Instance, Vehicle
from evrp.domain.solution import CostBreakdown
from evrp.ga.chromosome import Chromosome
from evrp.ga.local_search import local_search
from evrp.ga.neighbourhood import build_nn_lists
from evrp.ga.population import (
    BiasedFitnessPopulation,
    Individual,
    distinct_decoded_solutions,
    mean_pairwise_bpd,
)
from evrp.model.energy import EnergyModel
from evrp.optimise.evaluator import (
    EvaluationCache,
    EvaluationResult,
    Tier,
    _evaluate_route_tier,
    compute_routes_cost,
)
from evrp.optimise.split import prins_split
from evrp.optimise.station_insertion import build_corridor_table


def _rng(seed: int, stream: str, index: int = 0) -> np.random.Generator:
    payload = f"{seed}:{stream}:{index}".encode()
    digest = hashlib.sha256(payload).hexdigest()
    return np.random.default_rng(int(digest[:16], 16))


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
    corridor: list[list[list[int]]] | None = None,
) -> tuple[EvaluationResult, int]:
    """Split + evaluate a chromosome at the given cascade tier (T0 by default).

    When relaxed=True, time-window violations are admitted at omega_tw penalty
    instead of rejecting the arc. Capacity and SoC hard-floors remain strict.

    Split (routing) always uses the cheap T0 incremental check regardless of
    `tier` -- only the per-route cost evaluation of the resulting routes is
    tier-dispatched. This matches the cascade design (.claude/rules/
    optimiser.md): routing decisions stay on the fast path; T1/T2 refine the
    *cost* of routes whose structure T0 already chose.

    corridor: precomputed once in run_ga's setup and threaded through here,
    not rebuilt per chromosome -- see prins_split's own docstring
    (m7.md's twenty-eighth finding: rebuilding it per call was profiled at
    85% of total run_ga time on a 100-customer/21-station instance).
    """
    relaxed_flag = relaxed and (omega_tw > 0.0)
    try:
        routes, split_cost = prins_split(
            chrom.genes, instance, energy_model, vehicle, stations,
            relaxed=relaxed_flag, omega_tw=omega_tw,
            use_dual_guided_repair=use_dual_guided_repair,
            corridor=corridor,
            c_vehicle=c_vehicle,
        )
    except ValueError:
        routes = []

    n_vehicles = len(routes)

    if not routes:
        cost = CostBreakdown(
            distance=1e9,
            energy=0.0,
            time=1e9,
            penalty_tw=1e9,
            penalty_capacity=0.0,
            penalty_soc=0.0,
        )
        return (
            EvaluationResult(
                cost=cost,
                feasible=False,
                soc_arrival=[],
                violations={"time_window": 1e9},
                charge_kwh={},
            ),
            n_vehicles,
        )

    station_map = {s.id: s for s in instance.stations}
    total_distance = 0.0
    total_time = 0.0
    total_energy = 0.0
    total_penalty_tw = 0.0
    total_penalty_capacity = 0.0
    total_penalty_soc = 0.0
    feasible = True
    for route in routes:
        result = _evaluate_route_tier(
            route, instance, vehicle, energy_model, station_map,
            tier, cache, omega_cap, omega_tw, omega_soc,
        )
        total_distance += result.cost.distance
        total_time += result.cost.time
        total_energy += result.cost.energy
        total_penalty_tw += omega_tw * result.violations["time_window"]
        total_penalty_capacity += omega_cap * result.violations["capacity"]
        total_penalty_soc += omega_soc * result.violations["soc"]
        # Tier-agnostic feasibility: T1/T2's `result.feasible` means "the LP
        # solved" (via elastic slacks it always does), not "zero violations"
        # -- unlike T0's, where feasible already means exactly that. Judge
        # feasibility uniformly from the raw violations instead, so cascade
        # tier never changes what counts as feasible.
        if (
            result.violations["time_window"] > 0.0
            or result.violations["capacity"] > 0.0
            or result.violations["soc"] > 0.0
        ):
            feasible = False
    cost = CostBreakdown(
        distance=total_distance,
        energy=total_energy,
        time=total_time,
        penalty_tw=total_penalty_tw,
        penalty_capacity=total_penalty_capacity,
        penalty_soc=total_penalty_soc,
    )
    return (
        EvaluationResult(
            cost=cost,
            feasible=feasible,
            soc_arrival=[],
            violations={},
            charge_kwh={},
        ),
        n_vehicles,
    )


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
    diagnostics = {"ls_time_share": ..., "feasible_fractions": [...], ...}
    """
    n_customers = len(instance.customers)
    if n_customers == 0:
        return [], 0.0, 0, 0, {}

    mu = config.population_size
    lam = config.offspring_per_generation
    p_mut = config.p_mutation
    p_cross = config.crossover_rate
    tourn_k = config.tournament_size
    elite_n = config.elite_count
    budget = config.budget_seconds
    restart_thresh = config.restart_threshold
    max_gens = config.max_generations
    use_ls = config.use_local_search
    p_ls = config.p_ls
    ls_max_evals = config.ls_max_evals
    use_bf = config.use_biased_fitness
    n_elite = config.n_elite
    n_close = config.n_close
    use_subpops = config.use_subpops_and_adaptive
    target_ff = config.target_feasible_frac
    adapt_interval = config.penalty_adapt_interval
    use_dgr = config.use_dual_guided_repair
    omega_min = config.omega_min
    omega_max = config.omega_max

    # Adaptive penalty state
    omega_cap = config.omega_cap
    omega_tw = config.omega_tw
    omega_soc = config.omega_soc
    relaxed = use_subpops

    # Evaluation cascade (.claude/rules/optimiser.md, docs/02 sec 2.4): T0
    # for every individual every generation (always, via _evaluate_chromosome
    # above); T1 refines the top 20% of each generation's offspring; T2
    # refines the population's elites every t2_interval generations, and the
    # final reported solution. Memoised on route tuple via EvaluationCache.
    cascade_tier_name = config.cascade_tier
    if cascade_tier_name not in ("t0", "t1", "t2"):
        raise ValueError(f"unknown cascade_tier: {cascade_tier_name!r}")
    t2_interval = config.t2_interval
    cascade_cache = (
        EvaluationCache() if cascade_tier_name in ("t1", "t2") else None
    )

    pop = BiasedFitnessPopulation(max_size=mu + lam)

    # Precompute granular neighbourhoods
    customer_ids = list(range(1, n_customers + 1))
    nn_lists = build_nn_lists(instance.distance_m, customer_ids, gamma=20)

    # Precompute the station corridor table ONCE, like nn_lists above --
    # it only depends on static instance geometry, never on the giant tour
    # or generation. prins_split used to rebuild it internally on every
    # single call (once per chromosome evaluation); profiled at 85% of
    # total run_ga time on a 100-customer/21-station instance -- the
    # actual cause of an "M8 pilot is impossibly slow" investigation
    # turning out to be a performance bug, not a GA quality one (every
    # C5-scale investigation this session was too small to ever notice
    # it). See m7.md's twenty-eighth finding.
    corridor = build_corridor_table(instance) if instance.stations else None

    # Diagnostics
    t_ls_total = 0.0
    t_ga_start = time.perf_counter()
    feasible_fractions: list[float] = []
    omega_tw_trajectory: list[float] = []
    pool_feasible_sizes: list[int] = []
    pool_infeasible_sizes: list[int] = []
    adapt_events: list[dict] = []
    diversity_snapshots: list[dict] = []

    n_seeds = len(seed_population) if seed_population else 0
    nn_count = int(round(mu * config.nn_seed_fraction))
    for i in range(mu):
        if seed_population and i < n_seeds:
            chrom = seed_population[i].copy()
        elif i < nn_count and n_customers > 0:
            start = ((i % n_customers) + 1) if n_customers > 0 else 0
            chrom = Chromosome.nearest_neighbour(
                instance,
                vehicle,
                energy_model,
                _rng(seed, "nn_init", i),
                start_customer=start,
            )
        else:
            chrom = Chromosome.random(n_customers, _rng(seed, "init", i))
        eval_result, n_vehicles = _evaluate_chromosome(
            chrom, instance, vehicle, energy_model, stations,
            omega_cap=omega_cap, omega_tw=omega_tw, omega_soc=omega_soc,
            relaxed=relaxed, use_dual_guided_repair=use_dgr,
            c_vehicle=config.c_vehicle, corridor=corridor,
        )
        pop.insert(Individual(chrom, eval_result, n_vehicles, config,
                              instance=instance, vehicle=vehicle,
                              energy_model=energy_model,
                              station_map={s.id: s for s in instance.stations}))

    if use_bf:
        pop.recompute_biased_fitness(n_elite, n_close)

    best_individual = pop.best
    assert best_individual is not None
    print(
        f"  [gen   0] best={best_individual.cost:.2f} "
        f"veh={best_individual.n_vehicles} pop_size={len(pop)}"
    )

    gens_no_improve = 0
    generation = 0
    n_evaluations = mu
    offspring_idx = 0

    while generation < max_gens and (time.perf_counter() - t_ga_start) < budget:
        gen_batch: list[Individual] = []
        for _ in range(lam):
            if (time.perf_counter() - t_ga_start) >= budget:
                break

            rng_a = _rng(seed, "select", generation * lam + offspring_idx)
            rng_b = _rng(seed, "select", generation * lam + offspring_idx + lam)
            parent_a = pop.tournament_select_mixed(tourn_k, rng_a)
            parent_b = pop.tournament_select_mixed(tourn_k, rng_b)

            rng_cross = _rng(seed, "crossover", generation * lam + offspring_idx)
            # A 1-customer chromosome has no crossover to do (order_crossover
            # asserts >=2 genes) -- a real, reachable case once a scoped
            # re-optimisation (evrp.dynamic.reoptimise) can leave a vehicle
            # with a single remaining customer, not just a Solomon/Schneider
            # instance-size assumption.
            if n_customers >= 2 and rng_cross.random() < p_cross:
                child = order_crossover(
                    parent_a.chromosome, parent_b.chromosome, rng_cross
                )
            else:
                child = parent_a.chromosome.copy()

            if (
                parent_a.chromosome.genes == parent_b.chromosome.genes
                and tuple(child.genes) == tuple(parent_a.chromosome.genes)
            ):
                mut_rng = _rng(seed, "force_mut", generation * lam + offspring_idx)
                child = mutate(child, 1.0, mut_rng)
            else:
                rng_mut = _rng(seed, "mutation", generation * lam + offspring_idx)
                child = mutate(child, p_mut, rng_mut)

            eval_result, n_vehicles = _evaluate_chromosome(
                child, instance, vehicle, energy_model, stations,
                omega_cap=omega_cap, omega_tw=omega_tw, omega_soc=omega_soc,
                relaxed=relaxed, use_dual_guided_repair=use_dgr,
                c_vehicle=config.c_vehicle, corridor=corridor,
            )
            n_evaluations += 1
            ind = Individual(child, eval_result, n_vehicles, config,
                             instance=instance, vehicle=vehicle,
                             energy_model=energy_model,
                             station_map={s.id: s for s in instance.stations})

            # Local search on offspring
            if use_ls and rng_cross.random() < p_ls and ind.feasible:
                existing_routes = prins_split(
                    child.genes, instance, energy_model, vehicle, stations,
                    relaxed=relaxed, omega_tw=omega_tw,
                    use_dual_guided_repair=use_dgr, c_vehicle=config.c_vehicle,
                    corridor=corridor,
                )[0]
                if existing_routes:
                    improved_routes, ls_cost, ls_time = local_search(
                        child, existing_routes,
                        instance, vehicle, energy_model, stations,
                        nn_lists, c_vehicle=config.c_vehicle,
                        max_evals=ls_max_evals,
                        omega_cap=omega_cap, omega_tw=omega_tw, omega_soc=omega_soc,
                    )
                    t_ls_total += ls_time
                    if ls_cost < ind.cost:
                        # Build a chromosome from improved routes before evaluating
                        ls_genes = _routes_to_chromosome(improved_routes, set(stations))
                        ls_chrom = Chromosome(ls_genes)
                        ls_eval, ls_nv = _evaluate_chromosome(
                            ls_chrom, instance, vehicle, energy_model, stations,
                            omega_cap=omega_cap, omega_tw=omega_tw, omega_soc=omega_soc,
                            relaxed=relaxed, use_dual_guided_repair=use_dgr,
                            c_vehicle=config.c_vehicle, corridor=corridor,
                        )
                        ind = Individual(
                            ls_chrom, ls_eval, ls_nv, config,
                            instance=instance, vehicle=vehicle,
                            energy_model=energy_model,
                            station_map={s.id: s for s in instance.stations},
                            cached_routes=improved_routes,
                            cached_routes_cost=ls_cost,
                        )
                        n_evaluations += 1

            # cascade_tier "t0" (the default) inserts immediately, exactly as
            # before the cascade was added -- later offspring in the same
            # generation can select against earlier ones, an overlapping-
            # generation dynamic that batching would silently remove. T1/T2
            # batch instead, because the refinement below needs the whole
            # generation's costs to rank the top 20%.
            if cascade_tier_name == "t0":
                pop.insert(ind)
            else:
                gen_batch.append(ind)
            offspring_idx += 1

        # T1: refine the top 20% of this generation's offspring with the LP.
        # T0 already chose their routing; this only sharpens the cost of
        # routes that are already promising, so cheap T0 error doesn't bias
        # selection among the individuals actually competitive for survival.
        if cascade_tier_name in ("t1", "t2") and gen_batch:
            gen_batch.sort(key=lambda i: i.cost)
            n_refine = max(1, -(-len(gen_batch) * 20 // 100))  # ceil(20%)
            for ind in gen_batch[:n_refine]:
                eval_result, n_vehicles = _evaluate_chromosome(
                    ind.chromosome, instance, vehicle, energy_model, stations,
                    omega_cap=omega_cap, omega_tw=omega_tw, omega_soc=omega_soc,
                    relaxed=relaxed, tier=Tier.T1_LINEAR_LP, cache=cascade_cache,
                    use_dual_guided_repair=use_dgr, c_vehicle=config.c_vehicle,
                    corridor=corridor,
                )
                n_evaluations += 1
                ind.evaluation = eval_result
                ind.n_vehicles = n_vehicles
                ind.cached_routes = None
                ind.cached_routes_cost = None
            for ind in gen_batch:
                pop.insert(ind)

        # T2: refine the population's current elites every t2_interval
        # generations. Elites are the best few feasible individuals -- the
        # ones a proven-optimal charging schedule actually matters for.
        if (
            cascade_tier_name == "t2"
            and generation % t2_interval == 0
            and pop.feasible
        ):
            for ind in sorted(pop.feasible, key=lambda i: i.cost)[:n_elite]:
                eval_result, n_vehicles = _evaluate_chromosome(
                    ind.chromosome, instance, vehicle, energy_model, stations,
                    omega_cap=omega_cap, omega_tw=omega_tw, omega_soc=omega_soc,
                    relaxed=relaxed, tier=Tier.T2_SOS2_MILP, cache=cascade_cache,
                    use_dual_guided_repair=use_dgr, c_vehicle=config.c_vehicle,
                    corridor=corridor,
                )
                n_evaluations += 1
                ind.evaluation = eval_result
                ind.n_vehicles = n_vehicles
                ind.cached_routes = None
                ind.cached_routes_cost = None

        offspring_idx = 0
        generation += 1

        # Diversity snapshots at specified generations
        if generation in (25, 50, 100):
            all_pop = list(pop)
            unique_genes = set(tuple(ind.chromosome.genes) for ind in all_pop)
            diversity_snapshots.append(dict(
                gen=generation,
                unique=len(unique_genes),
                mean_bpd=mean_pairwise_bpd(all_pop),
                distinct_decoded=distinct_decoded_solutions(all_pop),
            ))

        if use_bf:
            pop.recompute_biased_fitness(n_elite, n_close)

        # Adaptive penalties
        if use_subpops and generation % adapt_interval == 0:
            ff = pop.feasible_fraction
            old_omega_tw = omega_tw
            if ff < target_ff - 0.05:
                omega_cap = min(omega_max, omega_cap * 1.2)
                omega_tw = min(omega_max, omega_tw * 1.2)
                omega_soc = min(omega_max, omega_soc * 1.2)
                adapt_events.append(dict(
                    gen=generation, ff=ff, old=old_omega_tw,
                    new=omega_tw, direction="up"))
            elif ff > target_ff + 0.05:
                omega_cap = max(omega_min, omega_cap / 1.2)
                omega_tw = max(omega_min, omega_tw / 1.2)
                omega_soc = max(omega_min, omega_soc / 1.2)
                adapt_events.append(dict(
                    gen=generation, ff=ff, old=old_omega_tw,
                    new=omega_tw, direction="down"))

        # Logging every 100 gens
        if generation % 100 == 0:
            ff = pop.feasible_fraction
            feasible_fractions.append(ff)
            omega_tw_trajectory.append(omega_tw)
            pool_feasible_sizes.append(len(pop.feasible))
            pool_infeasible_sizes.append(len(pop.infeasible))
            t_so_far = time.perf_counter() - t_ga_start
            ls_share = t_ls_total / t_so_far if t_so_far > 0 else 0.0
            current_best = pop.best
            best_cost_str = f"{current_best.cost:.2f}" if current_best else "inf"
            print(
                f"  [gen {generation:4d}] best={best_cost_str} "
                f"veh={current_best.n_vehicles if current_best else '?'} "
                f"ff={ff:.2f} "
                f"omega_tw={omega_tw:.1f} "
                f"ls_share={ls_share:.2f}"
            )

        current_best = pop.best
        if current_best is not None and current_best.cost < best_individual.cost:
            best_individual = current_best
            gens_no_improve = 0
        else:
            gens_no_improve += 1

        if gens_no_improve >= restart_thresh:
            pop = _diversify(
                pop, instance, vehicle, energy_model, stations,
                mu, elite_n, seed, generation,
                relaxed=relaxed, omega_cap=omega_cap, omega_tw=omega_tw,
                omega_soc=omega_soc, config=config, corridor=corridor,
            )
            if use_bf:
                pop.recompute_biased_fitness(n_elite, n_close)
            best_individual = pop.best
            gens_no_improve = 0

    # Final solution: prefer cached routes if LS ran
    if best_individual.cached_routes:
        best_routes = best_individual.cached_routes
    else:
        best_routes, _ = prins_split(
            best_individual.chromosome.genes, instance, energy_model, vehicle, stations,
            relaxed=relaxed, omega_tw=omega_tw, use_dual_guided_repair=use_dgr,
            c_vehicle=config.c_vehicle, corridor=corridor,
        )

    # Use cached cost if LS ran (already includes full formula);
    # otherwise recompute from the best individual's routes.
    if not best_routes:
        # The entire run never produced a single decodable chromosome
        # (prins_split fails on every genome tried, e.g. an instance with
        # a structurally-unfixable energy-hungry customer -- see m7.md's
        # nineteenth finding). Every branch below computes total_cost by
        # summing over `best_routes`; an empty list makes that sum
        # silently 0.0 -- a real VRP solution can never cost 0 (c_vehicle
        # alone guarantees >= 1000 for any nonempty route set), so this
        # was reporting the single worst possible outcome as the
        # cheapest. `best_individual.cost` already holds the correct
        # sentinel penalty from `_evaluate_chromosome`'s `routes=[]`
        # branch (the same 3e9-ish value logged as `best=...` throughout
        # the run) -- reuse it instead of re-deriving from empty routes.
        total_cost = best_individual.cost
    elif cascade_tier_name in ("t1", "t2"):
        # Final reported solution gets the deepest enabled tier's cost, per
        # the cascade design (.claude/rules/optimiser.md): whatever ran
        # per-generation traded accuracy for speed; the number actually
        # reported should be as accurate as the enabled tier allows.
        final_tier = (
            Tier.T2_SOS2_MILP if cascade_tier_name == "t2" else Tier.T1_LINEAR_LP
        )
        station_map = {s.id: s for s in instance.stations}
        total_cost = config.c_vehicle * len(best_routes)
        for route in best_routes:
            result = _evaluate_route_tier(
                route, instance, vehicle, energy_model, station_map,
                final_tier, cascade_cache, omega_cap, omega_tw, omega_soc,
            )
            total_cost += (
                result.cost.distance + result.cost.energy + result.cost.time
            )
            total_cost += omega_tw * result.violations["time_window"]
            total_cost += omega_cap * result.violations["capacity"]
            total_cost += omega_soc * result.violations["soc"]
    elif best_individual.cached_routes_cost is not None:
        total_cost = best_individual.cached_routes_cost
    else:
        station_map = {s.id: s for s in instance.stations}
        total_cost = compute_routes_cost(
            best_routes, instance, station_map, energy_model, vehicle,
            c_vehicle=config.c_vehicle,
        )

    # Final diversity snapshot
    all_pop = list(pop)
    unique_genes = set(tuple(ind.chromosome.genes) for ind in all_pop)
    diversity_snapshots.append(dict(
        gen=generation,
        unique=len(unique_genes),
        mean_bpd=mean_pairwise_bpd(all_pop),
        distinct_decoded=distinct_decoded_solutions(all_pop),
    ))

    wall = time.perf_counter() - t_ga_start
    ls_share = t_ls_total / wall if wall > 0 else 0.0

    diagnostics = {
        "ls_time_share": ls_share,
        "t_ls_total": t_ls_total,
        "wall_time": wall,
        "feasible_fractions": feasible_fractions,
        "omega_tw_trajectory": omega_tw_trajectory,
        "pool_feasible_sizes": pool_feasible_sizes,
        "pool_infeasible_sizes": pool_infeasible_sizes,
        "adapt_events": adapt_events,
        "diversity_snapshots": diversity_snapshots,
        "omega_cap_final": omega_cap,
        "omega_tw_final": omega_tw,
        "omega_soc_final": omega_soc,
    }

    return best_routes, total_cost, generation, n_evaluations, diagnostics


def _routes_to_chromosome(
    routes: list[list[int]], station_ids: set[int] = frozenset(),
) -> list[int]:
    """Encode routes back into a giant tour (strip depots and stations,
    concatenate). A chromosome is a permutation of customer IDs only
    (.claude/rules/optimiser.md) -- stations are inserted by the repair
    operator, never encoded as genes. Local search now legitimately leaves
    stations in `routes` (a separate bug, fixed the same session, used to
    silently drop them via prins_split's backtracking), so re-encoding an
    LS-improved route set back into a chromosome must filter them out too,
    not just the depot.
    """
    genes: list[int] = []
    for route in routes:
        for node in route:
            if node != 0 and node not in station_ids:
                genes.append(node)
    return genes


def _diversify(
    pop: BiasedFitnessPopulation,
    instance: Instance,
    vehicle: Vehicle,
    energy_model: EnergyModel | None,
    stations: dict[int, object],
    mu: int,
    elite_n: int,
    base_seed: int,
    generation: int,
    relaxed: bool = False,
    omega_cap: float = 1.0,
    omega_tw: float = 1.0,
    omega_soc: float = 1.0,
    config: GAConfig | None = None,
    corridor: list[list[list[int]]] | None = None,
) -> BiasedFitnessPopulation:
    """Restart: keep elites, replace rest with perturbed copies."""
    new_pop = BiasedFitnessPopulation(max_size=mu)
    elites = pop.feasible[:elite_n] if pop.feasible else pop.infeasible[:elite_n]
    for elite in elites:
        new_pop.insert(Individual(elite.chromosome.copy(), elite.evaluation,
                                  instance=elite.instance, vehicle=elite.vehicle,
                                  energy_model=elite.energy_model,
                                  station_map=elite.station_map))

    i = 0
    while len(new_pop) < mu:
        rng = _rng(base_seed, "restart_perturb", generation * mu + i)
        src = elites[i % len(elites)]
        child = mutate(src.chromosome, 0.5, rng)
        child = mutate(child, 0.5, rng)
        eval_result, n_vehicles = _evaluate_chromosome(
            child, instance, vehicle, energy_model, stations,
            omega_cap=omega_cap, omega_tw=omega_tw, omega_soc=omega_soc,
            relaxed=relaxed,
            c_vehicle=config.c_vehicle if config else 1000.0,
            use_dual_guided_repair=config.use_dual_guided_repair if config else False,
            corridor=corridor,
        )
        new_pop.insert(Individual(child, eval_result, n_vehicles, config,
                                  instance=instance, vehicle=vehicle,
                                  energy_model=energy_model,
                                  station_map={s.id: s for s in instance.stations}))
        i += 1

    return new_pop


# Lazy import to avoid circular imports
# local_search -> split -> evaluator -> engine
from evrp.ga.operators import mutate, order_crossover  # noqa: E402

__all__ = ["run_ga"]
