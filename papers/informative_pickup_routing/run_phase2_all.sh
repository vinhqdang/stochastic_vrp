#!/bin/bash
# Phase 2 driver: runs every experiment (E1, E2, E3) with 4 parallel jobs. Run from this directory.
#   OPENBLAS_NUM_THREADS=1 bash run_phase2_all.sh
set -u
export OPENBLAS_NUM_THREADS=1
D=../pickcast/code/data_cache
O=manuscript_results/phase2
SCR=${SCRATCH:-/tmp/ipr_phase2_daily}
mkdir -p $O/logs $O/e1 $O/e2 $O/e3 $SCR /tmp/gh_instances
J=$SCR/jobs.txt
: > $J
# heavy jobs first: operational replay with screen and sensitivity
for c in jl yt sh hz cq; do
  echo "python run_phase2_operational.py --csv $D/pickup_$c.csv --city $c --profile tight --sensitivity --output $O/e2/oper_sens_${c}_tight.csv > $O/logs/oper_sens_${c}_tight.log 2>&1" >> $J
  echo "python run_phase2_operational.py --csv $D/pickup_$c.csv --city $c --profile buffered --sensitivity --output $O/e2/oper_sens_${c}_buffered.csv > $O/logs/oper_sens_${c}_buffered.log 2>&1" >> $J
done
for t in flexibility new-edge; do for r in 1 2; do
  echo "python run_phase2_panel.py --cache /tmp/gh_instances --target $t --replicate $r --output $O/e2/panel_sens_${t}_${r}.csv > $O/logs/panel_sens_${t}_${r}.log 2>&1" >> $J
done; done
for c in yt sh hz cq; do
  echo "python run_lade_appointment_audit.py --csv $D/pickup_$c.csv --city $c --output $O/e1/appointment_$c.csv > $O/logs/audit_$c.log 2>&1" >> $J
  echo "python run_lade_dispatch.py --csv $D/pickup_$c.csv --city $c > $O/e1/lade_dispatch_$c.txt 2> $O/logs/dispatch_$c.log" >> $J
done
for c in jl yt sh hz cq; do
  echo "python run_phase2_audit.py --csv $D/pickup_$c.csv --city $c --output $O/e2/audit_sens_$c.csv > $O/logs/audit_sens_$c.log 2>&1" >> $J
  echo "python run_phase2_operational.py --csv $D/pickup_$c.csv --city $c --profile wide --output $O/e1/screen_${c}_wide.csv > $O/logs/screen_${c}_wide.log 2>&1" >> $J
done
for c in yt sh hz cq; do
  for p in tight wide buffered; do
    case $p in tight) f="";; wide) f="--window-minutes 120";; buffered) f="--window-minutes 120 --closing-buffer 30";; esac
    echo "python run_operational_replay.py --suite lade --csv $D/pickup_$c.csv --city $c $f --output $SCR/daily_${c}_$p.csv > $O/logs/operational_${c}_$p.log 2>&1 && python summarize_operational_replay.py $SCR/daily_${c}_$p.csv $O/e1/operational_${c}_$p.csv" >> $J
  done
done
for c in jl yt sh hz cq; do
  echo "python run_phase2_calibration.py --csv $D/pickup_$c.csv --city $c --output $O/e3/calibration_$c.csv > $O/logs/calibration_$c.log 2>&1" >> $J
done
xargs -P 4 -I{} bash -c "{}" < $J
echo ALL_DONE
