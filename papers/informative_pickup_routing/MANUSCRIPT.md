# Informative Early Visits for Reachable Standby Dispatch

Read the [PDF](informative_pickup_routing.pdf) or the [LaTeX source](informative_pickup_routing.tex).
The paper studies a fixed set of operating tours whose early visits
determine both posterior pickup information and deadline-feasible handoffs.
It characterizes the interaction through standby displacement prices,
proves a sharp advance-information bound, and derives Benders cuts
using only the joint score states of the visits selected by the current
plan.

The separate [two-epoch pilot](TWO_EPOCH_DISPATCH.md) studies lost standby
capacity between waves and reports where its gains replicate across the
road cases.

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
python run_dispatch_profiles.py

python run_road_dispatch.py > road_initial.txt
python run_road_dispatch.py --additional > road_additional.txt
python run_road_dispatch.py --windowed > road_windows.txt
python run_lade_dispatch.py --csv /tmp/lade/pickup_jl.csv > lade_dispatch.txt

python run_manuscript_experiments.py --output matched.csv
python run_manuscript_experiments.py --suite breakpoints \
  --methods benders benders-full expanded --seconds 1 --output breakpoints.csv
```

The operational study yields paired daily costs, emergency depot returns,
and late service starts. Run it on the road plans and the public LaDe-P
workloads with the same environments. Use an empty set of window flags for
the tight profile, `--window-minutes 120` for the opening-width sensitivity,
and `--window-minutes 120 --closing-buffer 30` for the shifted-window profile.

```bash
python run_operational_replay.py --suite city --output city_daily.csv
python run_operational_replay.py --suite lade --csv /tmp/lade/pickup_jl.csv --output lade_daily.csv
python summarize_operational_replay.py city_daily.csv city_cases.csv
python summarize_operational_replay.py lade_daily.csv lade_cases.csv
```

The transfer-duration sensitivity adds `--handoff-minutes 2` to the
shifted City command and to the tight and shifted LaDe-P commands.

The `operational_*` files in [the archived results](manuscript_results/)
contain the case means. Positive gain columns indicate reductions from
the named comparator. The geographic blocked contrast compares against
full dispatch at the geographic stage pair. The other contrasts compare
against full dispatch at the fitted stage pair. Rows from a common
geometry or holdout share demand days and are sensitivity settings.

The [archived experiment outputs](manuscript_results/) record solved
objectives, bounds, elapsed time, and recourse scenario counts for the
expanded MILP. The profile benchmark records single-cut times and rounding brackets.
The road replay files provide per-setting paired cost
contrasts and pooled Monte Carlo margins. The LaDe-P runner downloads and
checks the pinned dataset if the specified CSV is missing. Timings and time-limited
bounds can vary across runs. Road matrices and saved tours are in
[`svrpspd_wdro/data/City`](../../svrpspd_wdro/data/City) and
[`svrpspd_wdro/results/plans`](../../svrpspd_wdro/results/plans).
