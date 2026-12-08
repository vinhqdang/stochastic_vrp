#!/bin/bash
# After the base run: capacity sweep (R2-b) and refits (R2-e), every second snapshot day.
cd "$(dirname "$0")"
while [ $(ls manuscript_results/r2/e4/base_*.done 2>/dev/null | wc -l) -lt 12 ]; do sleep 60; done
./run_r2_all.sh p75 2 --capacity p75
./run_r2_all.sh p90 2 --capacity p90
./run_r2_all.sh uncap 2 --capacity uncap
./run_r2_all.sh roll92 2 --window roll92
./run_r2_all.sh win28 2 --window win28
echo chain done
