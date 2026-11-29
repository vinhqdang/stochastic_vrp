"""Measure held-out gains when pickup volume, dispersion, or dependence changes."""

import sys
from pathlib import Path

import numpy as np

from fee_frontier import with_fee
from route_menus import RouteMenus
from run_route_menus import build_menus, evaluate_policy


def main():
    engine = Path(__file__).resolve().parents[2] / "svrpspd_wdro"
    sys.path.insert(0, str(engine))
    sys.path.insert(0, str(engine / "scripts"))
    cases = [
        ("Nominal", 1.0, 0.30, 0.6, "gamma"),
        ("Moderate volume", 1.4, 0.30, 0.6, "gamma"),
        ("High control", 1.8, 0.30, 0.6, "gamma"),
        ("High lower CV", 1.8, 0.20, 0.6, "gamma"),
        ("High weaker correlation", 1.8, 0.30, 0.3, "gamma"),
        ("High independent stops", 1.8, 0.30, 0.0, "gamma"),
        ("High lognormal", 1.8, 0.30, 0.6, "lognormal"),
    ]
    names = [f"{city}-100-{i}" for city in ("HANOI", "HCMC") for i in (1, 2)]
    fees = (0, 5, 10, 15, 20)
    print("Model  Mean held-out saving at fees 0,5,10,15,20  Positive cases at 5  Range at 5")
    for label, volume, cv, rho, distribution in cases:
        gains = []
        for index, name in enumerate(names):
            menus, test = build_menus(
                name, "City", engine, np.random.default_rng(3915 + index), volume, 0,
                cv=cv, rho=rho, distribution=distribution,
            )
            for standby in (1, 2):
                model = RouteMenus(menus, standby)
                row = []
                for fee in fees:
                    result = with_fee(model, fee).solve()
                    assert result.cost - result.lower_bound <= 1e-8
                    prior = model.mean_score_plan(fee)
                    base = evaluate_policy(prior, test, standby, fee)
                    new = evaluate_policy(result.choices, test, standby, fee)
                    row.append((base - new).mean())
                gains.append(row)
        means = " ".join(f"{value:.5f}" for value in np.mean(gains, axis=0))
        selected = [row[1] for row in gains]
        positive = sum(value > 1e-9 for value in selected)
        print(f"{label}: {means}  {positive}/{len(gains)}  [{min(selected):.5f}, {max(selected):.5f}]")


if __name__ == "__main__":
    main()
