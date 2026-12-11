#!/bin/bash
# R7: per-part timing of the screen (row / box / combined bound, graph audit) on every cell, and the LP proposal +
# sample certificate on certified cells.  H = 20, p50, all days, same cell keys as manuscript_results/r3/e4/h20_*.csv.
# No exact search, no joint law (those columns are in the headline run).  Output manuscript_results/r7/e4/h20tim_*.csv.
cd "$(dirname "$0")"
export OUTDIR=manuscript_results/r7
mkdir -p $OUTDIR/logs
./run_r2_all.sh h20tim 1 --horizon 20 --capacity p50 --no-exact --no-joint --timing-split --lp-certified
echo "chain done $(date -u +%FT%TZ)"
