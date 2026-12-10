#!/bin/bash
# R4 chain: the H = 20 capacity family on the complementary (odd-index) days, so that with R3 it covers all 92 days.
cd "$(dirname "$0")"
export OUTDIR=manuscript_results/r3
mkdir -p $OUTDIR/e4 $OUTDIR/logs
for lv in p30 p40 p75 p90; do ./run_r2_all.sh h20${lv}o 2 --horizon 20 --capacity $lv --day-offset 1; done
./run_r2_all.sh h20unco 2 --horizon 20 --capacity uncap --day-offset 1
echo chain done
