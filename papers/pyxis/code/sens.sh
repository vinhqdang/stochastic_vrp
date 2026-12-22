#!/bin/bash
# bash sens.sh OUTDIR : sensitivity, K=2, T=12, high hazard, one change at a time; 4 processes
O=$1; mkdir -p $O; export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
M=price,pricec@0.02,closed,scaled@0.5,scaled@2,surv@0.6,surv@0.7,surv@0.8,surv@0.9,surv@0.95,surv5@0.6,surv5@0.7,surv5@0.8,surv5@0.9,surv5@0.95,level@0.05,level@0.1,level@0.2,level@0.4,surv@0.5,sres@5,sres@10,sres@15,rkey@5,rkey@10,rkopen@5,rkopen@10,rkopen@15,reserve@5,reserve@10,reserve@15,mix@5,mix@10
for c in $(seq 0 7); do for h in "bias0 sigB=0.01" "bias10 sigB=10" "leg20 cv_leg=0.2" "severe hz=0.036" "planhalf plan_hz=0.006" "plandouble plan_hz=0.024" "planflat hz_a=1.5 hz_b=-1.125 plan_hz_a=0 plan_hz_b=0"; do set -- $h; n=$1; shift; z="hz=0.012"; [[ "$*" == *" hz="* || "$1" == hz=* ]] && z=""
echo "[ -f $O/$n-$c.ok ] || { python3 run.py $O/$n-$c.part $c:213:8 2 12 $M tag=$n off=500 $z $* && mv $O/$n-$c.part $O/$n-$c.jsonl && touch $O/$n-$c.ok; }"; done; done | xargs -P 4 -I{} bash -c "{}"
