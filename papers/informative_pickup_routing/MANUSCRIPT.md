# Informative Early Visits for Reachable Standby Dispatch

Read the [PDF](informative_pickup_routing.pdf) or the [LaTeX source](informative_pickup_routing.tex).
The paper studies a fixed set of operating tours whose early visits
determine both posterior pickup information and deadline-feasible handoffs.
It characterizes the interaction through standby displacement prices,
proves a sharp advance-information bound, and derives Benders cuts
using only the joint score states of the visits selected by the current
plan.

## Reproduction

From this directory, use the shared repository environment with NumPy
and SciPy installed. Commands below assume that environment's Python
is on the path.

```bash
latexmk -pdf -halt-on-error informative_pickup_routing.tex

export OPENBLAS_NUM_THREADS=1
python run_reachable_dispatch.py
python run_dispatch_bounds.py --seconds 0.5 --nodes 1000000 --repeats 3
python run_dispatch_milp.py
python run_dispatch_benders.py

python run_road_dispatch.py > road_initial.txt
python run_road_dispatch.py --additional > road_additional.txt
python run_road_dispatch.py --windowed > road_windows.txt
python run_lade_dispatch.py --csv /tmp/lade/pickup_jl.csv > lade_dispatch.txt

python run_manuscript_experiments.py --output matched.csv
python run_manuscript_experiments.py --suite breakpoints \
  --methods benders benders-full expanded --seconds 1 --output breakpoints.csv
```

The [archived experiment outputs](manuscript_results/) record solved
objectives, bounds, elapsed time, and recourse scenario counts for the
expanded MILP. The road replay files provide per-setting paired cost
contrasts and pooled Monte Carlo margins. The LaDe-P runner downloads and
checks the pinned dataset if the specified CSV is missing. Timings and time-limited
bounds can vary across runs. Road matrices and saved tours are in
[`svrpspd_wdro/data/City`](../../svrpspd_wdro/data/City) and
[`svrpspd_wdro/results/plans`](../../svrpspd_wdro/results/plans).
