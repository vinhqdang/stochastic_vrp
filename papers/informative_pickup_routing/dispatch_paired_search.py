"""Sample and certify visit changes after uniform price screening."""

from dataclasses import dataclass
from itertools import product
from math import log, prod, sqrt

import numpy as np

from dispatch_bounds import matching_components, matching_values
from dispatch_milp import option_rows
from dispatch_screening import matching_envelope, plan_gains, potential_edge_rewards
from fleet_batches import Signal
from route_menus import RouteOption


@dataclass(frozen=True)
class PairedResult:
    choices: tuple[int, ...]
    plans: int
    changing_routes: int
    estimated_gain: float
    lower_gain: float
    upper_optimal_gain: float


def solve(model, reference, *, samples, confidence=0.95, max_plans=256, seed=0):
    """Return simultaneous sampled gain bounds relative to reference.

    The confidence statement assumes the finite rational model is given. Any
    model calibration must precede these independent common-quantile samples.
    """
    if samples < 1 or not 0 < confidence < 1:
        raise ValueError("Supply a positive sample size and a confidence level in (0, 1)")
    bounds, screening_bound = plan_gains(model, reference, compatible=True, probabilistic=True)
    retained = tuple(tuple(a for a, gain in enumerate(row) if gain >= -1e-9) for row in bounds)
    plans = prod(map(len, retained))
    if plans > max_plans:
        raise ValueError("Too many plans remain after screening")
    changing = tuple(i for i, options in enumerate(retained) if len(options) > 1)
    if plans == 1:
        return PairedResult(tuple(reference), 1, 0, 0.0, 0.0, 0.0)

    fixed = [option_rows([model.menus[i][a] for a in selected], model.charges[i][list(selected)])
             for i, selected in enumerate(retained)]
    original = tuple(retained[i].index(a) for i, a in enumerate(reference))
    extrema = np.array([np.asarray([state for state, _ in law]).max(axis=(0, 1)) for law in fixed])
    components = matching_components(extrema)
    chosen_cost = [[model.menus[i][a].cost - model.menus[i][reference[i]].cost for a in selected]
                   for i, selected in enumerate(retained)]
    # A uniform sampled improvement is needed only for components whose menu can change.
    cases = []
    for rows, standbys in components:
        if not any(i in changing for i in rows):
            continue
        local = tuple(np.asarray([state for state, _ in fixed[i]])[:, :, standbys] for i in rows)
        cdfs = tuple(np.cumsum([p for _, p in fixed[i]])[:-1] for i in rows)
        cases.append((rows, local, cdfs))

    menu_vectors = list(product(*(range(len(row)) for row in retained)))
    gains = np.zeros(plans)
    spans = np.zeros(plans)
    rival_rewards = potential_edge_rewards(model)
    # Encoding each fixed realized row by score zero and minus its rewards
    # as adjustments lets the same deterministic price envelope bound the range.
    deterministic = RouteOption(0, Signal(((0, 1),), 0))
    width = {}
    for i in changing:
        rivals = np.delete(rival_rewards, i, axis=0)
        for a in range(len(retained[i])):
            if a == original[i]:
                width[i, a] = 0.0
                continue
            upward = downward = 0.0
            for state, _ in fixed[i]:
                before = np.where(np.asarray(state[original[i]]) > 0, -np.asarray(state[original[i]]), np.inf)
                after = np.where(np.asarray(state[a]) > 0, -np.asarray(state[a]), np.inf)
                upward = max(upward, matching_envelope(deterministic, deterministic, after, before, rivals))
                downward = max(downward, matching_envelope(deterministic, deterministic, before, after, rivals))
            width[i, a] = upward + downward
    for j, plan in enumerate(menu_vectors):
        gains[j] = -sum(chosen_cost[i][a] for i, a in enumerate(plan))
        spans[j] = sum(width[i, plan[i]] for i in changing)

    rng = np.random.default_rng(seed)
    for start in range(0, samples, 128):
        draws = rng.random((min(128, samples - start), len(model.menus)))
        for rows, local, cdfs in cases:
            states = tuple(np.searchsorted(cdf, draws[:, i]) for i, cdf in zip(rows, cdfs))
            matrices = tuple(values[state] for values, state in zip(local, states))
            values = {}
            combinations = {tuple(plan[i] for i in rows) for plan in menu_vectors}
            for combination in combinations:
                weights = np.stack([matrix[:, a] for a, matrix in zip(combination, matrices)], axis=1)
                values[combination] = matching_values(weights)
            base = values[tuple(original[i] for i in rows)]
            for j, plan in enumerate(menu_vectors):
                gains[j] += (values[tuple(plan[i] for i in rows)] - base).sum() / samples
    radii = spans * sqrt(log(2 * (plans - 1) / (1 - confidence)) / (2 * samples))
    lower = gains - radii
    best = int(lower.argmax())
    plan = tuple(row[a] for row, a in zip(retained, menu_vectors[best]))
    return PairedResult(plan, plans, len(changing), float(gains[best]), float(lower[best]),
                        min(screening_bound, float((gains + radii).max())))
