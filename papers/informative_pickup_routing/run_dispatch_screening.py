"""Verify the price-envelope computation against independent exact references."""

from itertools import product
from random import Random

import numpy as np

from dispatch_bounds import DispatchMenus, assignment_value
from dispatch_milp import option_rows
from dispatch_screening import matching_envelope, opportunity_threshold_bound, plan_gains
from fleet_batches import Signal
from route_menus import RouteOption
from run_dispatch_bounds import synthetic


def verify():
    rng = Random(7241)
    for case in range(120):
        n = 1 + case % 4
        caps = np.array([rng.randrange(5) for _ in range(n)], dtype=float)
        opts = [RouteOption(0, Signal(((rng.randrange(-4, 6), 0.25), (rng.randrange(6, 13), 0.75)), 0))
                for _ in range(2)]
        fees = np.array([[rng.choice((-3, -1, 0, 2, 4, np.inf)) for _ in range(n)] for _ in opts])
        bound, price = opportunity_threshold_bound(*opts, *fees, caps)
        assert abs(matching_envelope(*opts, *fees, np.diag(caps)) - bound) < 1e-9
        assert np.all(price >= 0) and np.all(price <= caps)
        direct = []
        for option, row in zip(opts, fees):
            value = 0
            for z, p in option.signal.outcomes:
                rival = np.diag(price)
                reward = np.maximum(0, z - row)
                value += p * (assignment_value(np.vstack((rival, reward))) - price.sum())
            direct.append(value)
        assert abs(bound - (direct[0] - direct[1])) < 1e-10
        for prices in product(*(np.linspace(0, cap, 5) for cap in caps)):
            gain = [sum(p * max(0, z - min(row + prices)) for z, p in option.signal.outcomes)
                    for option, row in zip(opts, fees)]
            assert gain[0] - gain[1] <= bound + 1e-10
    for case in range(12):
        model = synthetic(3 + case % 2, 2 + case % 2, case + 414, heterogeneous=True)
        reference = model.prior_plan()
        robust, certificate = plan_gains(model, reference)
        tiered, tighter = plan_gains(model, reference, probabilistic=True)
        full, tightest = plan_gains(model, reference, probabilistic=True, compatible=True)
        value = model.cost(reference)
        optimum = min(model.cost(a) for a in product(*model.options))
        assert value - optimum <= tightest + 1e-9 <= tighter + 2e-9 <= certificate + 3e-9
        for i, base in enumerate(reference):
            law = option_rows(model.menus[i], model.charges[i])
            for a in model.options[i]:
                old = sum(p * max(0, max(x - y for x, y in zip(r[a], r[base]))) for r, p in law)
                old -= model.menus[i][a].cost - model.menus[i][base].cost
                assert robust[i][a] <= old + 1e-9
                assert tiered[i][a] <= robust[i][a] + 1e-9
                assert full[i][a] <= tiered[i][a] + 1e-9
    # One rival can support one expensive price, so the incumbent always retains one open substitute.
    local = RouteOption(0, Signal(((10, 1.0),), 0))
    assert matching_envelope(local, local, np.array([0., np.inf, np.inf]), np.array([np.inf, 0., 0.]),
                             np.array([[0., 9., 9.]])) == 0
    print("120 displacement envelopes matched independently evaluated dedicated rival matchings.")
    print("On 12 exact menus, all regret certificates held and improved or tied row-state screening.")


if __name__ == "__main__":
    verify()
