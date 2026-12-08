# EXPERIMENT D dev gates

| gate | result |
|---|---|
| G1 pipeline | PASS |
| G2 generator | PASS |
| G3 sanity | FAIL |

## G1 pipeline

- finite costs: yes (non-finite values: 0)
- missing (job, arm) combinations: 0
- oracle-vs-arm comparisons (job means): 6200
- violations (oracle mean > arm mean + 1e-09): 0
- worst excess of oracle over an arm: 0.000e+00

## G2 generator (mean net load at the last stop, pooled over route-mappings)

| source | gen W_m | hist W_m | rel. diff | pass (<= 5%) | mean rho_d | mean rho_p | mean rho_pd |
|---|---|---|---|---|---|---|---|
| hz | 41633.4 | 41237.3 | 0.96% | PASS | 0.1601 | 0.1437 | 0.0396 |
| cq | 37945.7 | 37945.6 | 0.00% | PASS | 0.0725 | 0.0612 | -0.0055 |
| sh | 42394.3 | 42137.2 | 0.61% | PASS | 0.1518 | 0.1282 | -0.0375 |
| divvy | 41217.5 | 41237.3 | 0.05% | PASS | 0.5207 | 0.5316 | 0.5481 |

## G3 sanity (pooled total cost, baton_eq vs none)

| source | baton total | none total | pass |
|---|---|---|---|
| hz | 168604.1698 | 152672.6645 | FAIL |
| cq | 253363.5151 | 273665.3125 | PASS |
| sh | 142195.5006 | 141609.3327 | FAIL |
| divvy | 189034.1745 | 240130.9471 | PASS |
