#!/bin/bash
# bash sens2.sh OUTDIR : methods added to the sensitivity runs after the second review; 4 processes
O=$1; mkdir -p $O; export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
M=rkeyp@5,rkeyp@10,rkeyp@15,rkopenp@5,rkopenp@10,rkopenp@15,smix@5,smix@10,state@0,state@0.02
for c in $(seq 0 7); do for h in "bias0 sigB=0.01" "bias10 sigB=10" "leg20 cv_leg=0.2" "severe hz=0.036" "planhalf plan_hz=0.006" "plandouble plan_hz=0.024" "planflat hz_a=1.5 hz_b=-1.125 plan_hz_a=0 plan_hz_b=0"; do set -- $h; n=$1; shift; z="hz=0.012"; [[ "$*" == *" hz="* || "$1" == hz=* ]] && z=""
echo "[ -f $O/$n-$c.ok ] || { python3 run.py $O/$n-$c.part $c:213:8 2 12 $M tag=$n off=500 $z $* && mv $O/$n-$c.part $O/$n-$c.jsonl && touch $O/$n-$c.ok; }"; done; done | xargs -P 4 -I{} bash -c "{}"
