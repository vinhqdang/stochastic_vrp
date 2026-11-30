#!/bin/sh
# Replay under other orientations of the customer-to-station mapping
# (run from svrpspd_wdro/). Output: results/tempo_pool/r1_<fam>_divvy_o<k>.csv
set -e
for o in 1 2 4; do for f in Dethloff SalhiNagy City; do
  python3 scripts/tempo_r1_eval.py fam=$f scen=divvy orient=$o pols=fixed,route,full,zone,hier_eb,known tag=_divvy_o$o
done; done
echo ORIENT_DONE
