# When Should a Route Change Its First Pickup?

Read the [PDF](informative_pickup_routing.pdf) or the [LaTeX source](informative_pickup_routing.tex).
The paper studies a fixed set of operating tours whose early visits
determine both posterior pickup information and deadline-feasible handoffs.
It characterizes the interaction through standby displacement prices,
proves a sharp advance-information bound, and derives Benders cuts
using only the joint score states of the visits selected by the current
plan.

The price-envelope screen bounds the gain from changing a visit
before stochastic search. The new main evidence uses published
time-window tours and recorded LaDe appointments. The LaDe
archive contains aggregate snapshot statistics.

The exact valuation results separate hard cases with maximum standby
degree three from elementary degree-two cases. For a given bounded-width
standby decomposition, options with at most two equally rewarded eligible
standbys also admit a tight cut oracle. The archived runs cover the
[counting reduction](manuscript_results/sparse_rank_reduction.txt) and
[valuation and cut computations](manuscript_results/sparse_rank_treewidth.txt).

The complete visit-selection results cover heterogeneous transfer
charges. The width method takes a supplied nice decomposition of
the union graph over all options. The proposal LP works without
a decomposition and returns a deterministic visit plan. The
[archived comparison](manuscript_results/complete_visit_selection.txt)
records full selection, exact reevaluation on the width-two chains,
and simulated central rematching on larger geometric menus.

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
python run_dispatch_rank_hardness.py
python run_dispatch_treewidth.py
python run_dispatch_selection.py

python run_road_dispatch.py > road_initial.txt
python run_road_dispatch.py --additional > road_additional.txt
python run_road_dispatch.py --windowed > road_windows.txt
python run_lade_dispatch.py --csv /tmp/lade/pickup_jl.csv > lade_dispatch.txt

python run_manuscript_experiments.py --output matched.csv
python run_manuscript_experiments.py --suite breakpoints \
  --methods benders benders-full expanded --seconds 1 --output breakpoints.csv
```

The price-envelope verification, controlled runtime benchmark, and
appointment panels use these commands.

```bash
python run_dispatch_screening.py
python run_dispatch_paired_search.py
python run_dispatch_screening_benchmark.py > price_screening_runtime.csv

for design in flexibility new-edge; do
  for replicate in 1 2; do
    python run_vrptw_policy_panel.py --cache /tmp/gh_instances \
      --target "$design" --replicate "$replicate" \
      --output "appointment_vrptw_${design}_${replicate}.csv"
  done
done
python run_lade_appointment_audit.py --csv /tmp/lade/pickup_jl.csv \
  --output appointment_lade.csv
```

Use the same pinned Jilin file and checksum as the LaDe replay.
The archive at the [LaDe dataset](https://huggingface.co/datasets/Cainiao-AI/LaDe)
provides the underlying file. The experiment outputs are in
[manuscript_results](manuscript_results/).

The solver-integration comparison runs projected, exact profile, and
hybrid Benders against the expanded MILP. The continuous suite measures
certificates for the original objective when only cut prices are rounded.
Use one CPU per timed process, as in the archived runs.

```bash
for suite in matched breakpoints profiles; do
  python run_manuscript_experiments.py --suite "$suite" --seconds 2 --repeats 3 \
    --methods benders benders-profile benders-hybrid expanded --output "global_$suite.csv"
done
python run_manuscript_experiments.py --suite profiles --case grid4-24- --seconds 5 \
  --methods benders-stream benders-hybrid --output global_stream.csv
python run_manuscript_experiments.py --suite continuous --seconds 2 \
  --methods benders benders-hybrid benders-rounded --output global_continuous.csv
```

The `global_*` archived files record the complete master results. For
rounded Benders, the cost column is a certified upper bound on the
original cost of its incumbent. The Python solver's `return_plan=True`
option also returns the actual visits when an incumbent is available.

The external VRPTW comparison reads public Gehring–Homberger instances
and best-known routes from the [pinned PyVRP benchmark archive](https://github.com/PyVRP/Instances/tree/7474b068a8effa7f39448b241314b615c9271525/VRPTW).
The runner caches untouched source files and records their hashes with the
solver results. It checks nominal capacity, time windows, customer coverage,
and published distance before constructing stochastic dispatch menus.

```bash
for protocol in departure checkpoint shared aligned; do
  python run_external_vrptw.py --cache /tmp/gh_instances --protocol "$protocol" \
    --output "external_vrptw_$protocol.csv"
done
```

The `external_vrptw_*` archives retain every case, including cases with one
visit vector. Each `undominated_active_multioption` count refers to routes
with positive standby rewards and at least two options after the diagnostic
dominance test. The solver runs use the original menu without that diagnostic
pruning. In the aligned sensitivity, time-window widths remain unchanged and
each route's calendar is translated to synchronize the epoch.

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
