#!/bin/bash
# After the base run: capacity sweep (R2-b) and refits (R2-e), every second snapshot day.
cd "$(dirname "$0")"
./run_r2_all.sh p75 2 --capacity p75
./run_r2_all.sh p90 2 --capacity p90
./run_r2_all.sh uncap 2 --capacity uncap
./run_r2_all.sh roll92 2 --window roll92
./run_r2_all.sh win28 2 --window win28
echo chain done
