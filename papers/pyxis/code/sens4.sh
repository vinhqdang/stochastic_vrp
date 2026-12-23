#!/bin/bash
# bash sens4.sh OUTDIR : added after the fourth review. (a) wrong hazard map on the hazard fields and random numbers of the main experiment with all its parameter grids; (b) random keys with ten times the budget; 4 processes
O=$1; mkdir -p $O; export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
g(){ for a in ${2//,/ }; do printf ",$1@$a"; done; }
S=0.1,0.3,0.5,0.6,0.7,0.8,0.9,0.95
A=price,pricec@0.02,state@0,state@0.02$(g const 0,0.005,0.01,0.02,0.05,0.1,0.2)$(g level 0.005,0.01,0.02,0.05,0.1,0.2,0.4,0.7)$(g surv $S)$(g surv5 $S)$(g surv2 0.3,0.5,0.7,0.9)$(g surv0 0.3,0.5,0.7,0.9)$(g reserve 0,2.5,5,10,15)$(g sres 0,2.5,5,10,15)$(g rkey 0,2.5,5,10,15)$(g rkopen 0,5,10,15,20)$(g rkeyp 0,2.5,5,10,15)$(g rkopenp 2.5,5,10,15,20)
B=rkeyx@5,rkeyx@10,rkeyx@15,rkopenx@10,rkopenx@15,rkopenx@20
H="off=400 hz=0.012 hz_a=1.5 hz_b=-1.125"
for h in "flat $A plan_hz_a=0 plan_hz_b=0" "budget $B"; do for c in $(seq 0 15); do set -- $h; n=$1; M=$2; shift 2
echo "[ -f $O/$n-$c.ok ] || { rm -f $O/$n-$c.part; python3 run.py $O/$n-$c.part $c:213:16 1,2,4 12 $M tag=$n $H $* && mv $O/$n-$c.part $O/$n-$c.jsonl && touch $O/$n-$c.ok; }"; done; done | xargs -P 4 -I{} bash -c "{}"
