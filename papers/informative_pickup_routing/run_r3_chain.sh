#!/bin/bash
# R3 chain: H = 20 headline and capacity family (sequential; each job via run_r2_all.sh, resumable via .done files).
cd "$(dirname "$0")"
export OUTDIR=manuscript_results/r3
mkdir -p $OUTDIR/e4 $OUTDIR/logs
./run_r2_all.sh h20    1 --horizon 20 --capacity p50
./run_r2_all.sh h20p75 2 --horizon 20 --capacity p75
./run_r2_all.sh h20p90 2 --horizon 20 --capacity p90
./run_r2_all.sh h20p30 2 --horizon 20 --capacity p30
./run_r2_all.sh h20p40 2 --horizon 20 --capacity p40
./run_r2_all.sh p30    2 --capacity p30
./run_r2_all.sh p40    2 --capacity p40
./run_r2_all.sh h20unc 2 --horizon 20 --capacity uncap
echo chain done
