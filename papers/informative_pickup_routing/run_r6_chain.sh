#!/bin/bash
# R6 chain: the remaining assumed inputs of round-6 item M2 (reviews/internal_review_round6_2026-12-11.md).
# All runs: H = 20, capacity p50, ALL days, five cities, same cell keys as manuscript_results/r3/e4/h20_*.csv.
# One input at a time, everything else at the paper's default.  Resumable via .done markers.
#   bayrnd  --bays random     standby bays at seed-0 uniform points in the region box (default: next to first stops)
#   emghi   --f-emg 80        emergency callout fee x2 (default 40)
#   emglo   --f-emg 20        emergency callout fee x0.5
#   kmhi    --c-km 0.20       running cost per km x2 (default 0.10)
# Wall time: about 2 h per variant on 4 cores.
# Usage: ./run_r6_chain.sh [variant ...]   (default: all, in the order below)
cd "$(dirname "$0")"
export OUTDIR=manuscript_results/r6
mkdir -p $OUTDIR/e4 $OUTDIR/logs
COMMON="--horizon 20 --capacity p50"
ALL="bayrnd emghi kmhi emglo"
for v in ${@:-$ALL}; do
  case $v in
    bayrnd) ./run_r2_all.sh h20bayrnd 1 $COMMON --bays random ;;
    emghi)  ./run_r2_all.sh h20emghi  1 $COMMON --f-emg 80 ;;
    emglo)  ./run_r2_all.sh h20emglo  1 $COMMON --f-emg 20 ;;
    kmhi)   ./run_r2_all.sh h20kmhi   1 $COMMON --c-km 0.20 ;;
    *) echo "unknown variant $v"; exit 1 ;;
  esac
done
echo chain done
