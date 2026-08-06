"""GA engine — main loop from docs/04 §4.8.

Termination: wall-clock budget (primary) and stall count (secondary).
Optional seed population for warm-start (M11).

T0 evaluation only in this milestone. T1/T2 cascaded later.
"""

from __future__ import annotations

import hashlib
import time

import numpy as np

from evrp.config import GAConfig
from evrp.domain.entities import Instance, Vehicle
from evrp.domain.solution import CostBreakdown
from evrp.ga.chromosome import Chromosome
from evrp.ga.operators import mutate, order_crossover
from evrp.ga.population import Individual, Population
from evrp.model.energy import EnergyModel
from evrp.optimise.evaluator import EvaluationResult, evaluate_route
from evrp.optimise.split import prins_split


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
) -> tuple[EvaluationResult, int]:
    """Split + T0 evaluate a chromosome.

    Returns (EvaluationResult, n_vehicles).  The EvaluationResult holds the
    cost/penalty/feasibility; n_vehicles feeds the cost-weighted fitness.
    """
    try:
        routes, split_cost = prins_split(
            chrom.genes, instance, energy_model, vehicle, stations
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
        result = evaluate_route(
            route, instance, energy_model, vehicle, station_map
        )
        total_distance += result.cost.distance
        total_time += result.cost.time
        total_energy += result.cost.energy
        total_penalty_tw += result.cost.penalty_tw
        total_penalty_capacity += result.cost.penalty_capacity
        total_penalty_soc += result.cost.penalty_soc
        if not result.feasible:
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
) -> tuple[list[list[int]], float, int, int]:
    """Run the GA. See docs/04 §4.8.

    Returns (best_routes, best_cost, generations, n_evaluations).
    """
    n_customers = len(instance.customers)
    if n_customers == 0:
        return [], 0.0, 0, 0

    mu = config.population_size
    lam = config.offspring_per_generation
    p_mut = config.p_mutation
    p_cross = config.crossover_rate
    tourn_k = config.tournament_size
    elite_n = config.elite_count
    budget = config.budget_seconds
    restart_thresh = config.restart_threshold
    max_gens = config.max_generations

    pop = Population(max_size=mu + lam)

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
            chrom, instance, vehicle, energy_model, stations
        )
        pop.insert(Individual(chrom, eval_result, n_vehicles, config))

    best_individual = pop.best
    assert best_individual is not None
    print(
        f"  [gen   0] best={best_individual.fitness:.2f} "
        f"veh={best_individual.n_vehicles} pop_size={len(pop)}"
    )

    gens_no_improve = 0
    generation = 0
    n_evaluations = mu
    t0 = time.perf_counter()
    offspring_idx = 0

    while generation < max_gens and (time.perf_counter() - t0) < budget:
        for _ in range(lam):
            if (time.perf_counter() - t0) >= budget:
                break

            rng_a = _rng(seed, "select", generation * lam + offspring_idx)
            rng_b = _rng(seed, "select", generation * lam + offspring_idx + lam)
            parent_a = pop.tournament_select(tourn_k, rng_a)
            parent_b = pop.tournament_select(tourn_k, rng_b)

            rng_cross = _rng(seed, "crossover", generation * lam + offspring_idx)
            if rng_cross.random() < p_cross:
                child = order_crossover(
                    parent_a.chromosome, parent_b.chromosome, rng_cross
                )
            else:
                child = parent_a.chromosome.copy()

            # When both parents are identical, OX produces the parent
            # unchanged. Force mutation so the child is actually new.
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
                child, instance, vehicle, energy_model, stations
            )
            n_evaluations += 1
            pop.insert(Individual(child, eval_result, n_vehicles, config))
            offspring_idx += 1

        offspring_idx = 0
        generation += 1

        current_best = pop.best
        if current_best is not None and current_best.fitness < best_individual.fitness:
            best_individual = current_best
            gens_no_improve = 0
        else:
            gens_no_improve += 1

        if generation % 50 == 0:
            distinct = len({tuple(ind.chromosome.genes) for ind in pop})
            print(
                f"  [gen {generation:4d}] best={best_individual.fitness:.2f} "
                f"veh={best_individual.n_vehicles} "
                f"distinct_in_pop={distinct}/{len(pop)} "
                f"no_improve={gens_no_improve}"
            )

        if gens_no_improve >= restart_thresh:
            pop = _diversify(
                pop, instance, vehicle, energy_model, stations,
                mu, elite_n, seed, generation,
            )
            best_individual = pop.best
            gens_no_improve = 0

    best_routes, _ = prins_split(
        best_individual.chromosome.genes, instance, energy_model, vehicle, stations
    )
    station_map = {s.id: s for s in instance.stations}
    total_cost = 0.0
    for route in best_routes:
        result = evaluate_route(route, instance, energy_model, vehicle, station_map)
        total_cost += (
            config.c_vehicle
            + result.cost.distance
            + result.cost.energy
            + result.cost.time
            + result.cost.penalty
        )

    return best_routes, total_cost, generation, n_evaluations


def _diversify(
    pop: Population,
    instance: Instance,
    vehicle: Vehicle,
    energy_model: EnergyModel | None,
    stations: dict[int, object],
    mu: int,
    elite_n: int,
    base_seed: int,
    generation: int,
) -> Population:
    """Restart: keep elites, replace rest with perturbed copies."""
    new_pop = Population(max_size=mu)
    elites = pop.individuals[:elite_n]
    for elite in elites:
        new_pop.insert(Individual(elite.chromosome.copy(), elite.evaluation))

    i = 0
    while len(new_pop) < mu:
        rng = _rng(base_seed, "restart_perturb", generation * mu + i)
        src = elites[i % len(elites)]
        child = mutate(src.chromosome, 0.5, rng)
        child = mutate(child, 0.5, rng)
        eval_result = _evaluate_chromosome(
            child, instance, vehicle, energy_model, stations
        )
        new_pop.insert(Individual(child, eval_result))
        i += 1

    return new_pop


__all__ = ["run_ga"]