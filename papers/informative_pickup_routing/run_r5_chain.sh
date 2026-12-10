#!/bin/bash
# R5 chain: sensitivity of the realised gain to the assumed operational inputs (round-5 item M3) and the Section 5-6
# methods on the cells the exact search skips (item S2, S1).  All runs: H = 20, capacity p50, ALL days (day step 1),
# the five cities, same cell keys as manuscript_results/r3/e4/h20_*.csv.  Resumable via .done markers.
#
# Sensitivity design (one input at a time, everything else at the paper's default; the default run is the existing
# h20 files).  Standbys 2 and 4 are inside every run, so there is no standby variant.  The three inputs are the ones
# whose values the paper assumes, not estimates from data, and that move the gain most plausibly (round-5 M3):
#   fee   --transfer-fee  default 5.0   variants 2.5 and 10   (x0.5 and x2, the multipliers named in the review)
#   speed --speed         default 25    variants 15 and 40 km/h (the paper's own speed range, Section 3.6 / Table S14:
#                                       15, 20, 25, 30, 40 km/h; the two ends)
#   resp  --response      default 8     variants 4 and 15 min  (15 is the paper's second allowance; 4 halves the default)
# Not run: bay placement depot (no new edges, gain is zero by construction: state it in the text), random bays and the
# closing-only design (the pipeline already has per-cell files for strict_open = 0/1 and standbys 2/4; the split by
# these two columns needs no rerun), emergency fee and km price (cost scale; --f-emg and --c-km exist if wanted).
#
# Section 5-6 variants (rows restricted so that they are cheap; no exact search, no joint law):
#   skm   LP proposal + sample certificate + retained-plan count on ALL uncertified cells (skipped on size and the
#         searched ones), so that realised gain can be compared with exact search from the r3 files (join on keys).
#         The simultaneous paired search (<= 256 retained plans) is opt-in (add --simultaneous: ~+15 s per large cell).
#   cert  exact search on certified cells only: seconds avoided by the screen and a check that fitted regret is 0.
# Wall time: about 2 h per sensitivity variant on 4 cores (the h20 files took ~2 h per full pass); skm and cert are
# about 2 h and 1.5 h (screen-dominated; the screen runs on every cell).
#
# Usage: ./run_r5_chain.sh [variant ...]   (default: all variants, in the order below)
cd "$(dirname "$0")"
export OUTDIR=manuscript_results/r5
mkdir -p $OUTDIR/e4 $OUTDIR/logs
COMMON="--horizon 20 --capacity p50"
ALL="feehi feelo spd15 spd40 resp15 resp4 skm cert"
for v in ${@:-$ALL}; do
  case $v in
    feelo)  ./run_r2_all.sh h20feelo  1 $COMMON --transfer-fee 2.5 ;;
    feehi)  ./run_r2_all.sh h20feehi  1 $COMMON --transfer-fee 10 ;;
    spd15)  ./run_r2_all.sh h20spd15  1 $COMMON --speed 15 ;;
    spd40)  ./run_r2_all.sh h20spd40  1 $COMMON --speed 40 ;;
    resp4)  ./run_r2_all.sh h20resp4  1 $COMMON --response 4 ;;
    resp15) ./run_r2_all.sh h20resp15 1 $COMMON --response 15 ;;
    skm)    ./run_r2_all.sh h20skm    1 $COMMON --rows uncertified --no-exact --no-joint --skipped-methods ;;
    cert)   ./run_r2_all.sh h20cert   1 $COMMON --rows certified --no-joint --time-certified ;;
    *) echo "unknown variant $v"; exit 1 ;;
  esac
done
echo chain done
