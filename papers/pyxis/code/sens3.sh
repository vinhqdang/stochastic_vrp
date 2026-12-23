#!/bin/bash
# bash sens3.sh OUTDIR : added after the third review: ends of the parameter grids for the two rows with other gauge errors, and the wrong hazard map for one and four drones; 4 processes
O=$1; mkdir -p $O; export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
L=reserve@2.5,sres@2.5,rkeyp@2.5,rkopenp@2.5,surv2@0.5,surv2@0.7,surv2@0.9
U=reserve@20,sres@20,rkeyp@20,rkopenp@20,surv15@0.5,surv15@0.7,surv15@0.9
A=price,pricec@0.02,closed,state@0,state@0.02,const@0.005,const@0.01,const@0.02,const@0.05,const@0.1,const@0.2,surv@0.5,surv@0.7,surv@0.8,surv@0.9,surv5@0.5,surv5@0.8,surv2@0.3,surv2@0.7,level@0.02,level@0.05,level@0.1,level@0.2,level@0.4,sres@0,sres@2.5,sres@5,sres@10,sres@15,reserve@0,reserve@2.5,reserve@5,reserve@10,reserve@15,rkeyp@0,rkeyp@2.5,rkeyp@5,rkeyp@10,rkeyp@15,rkopenp@2.5,rkopenp@5,rkopenp@10,rkopenp@15
F="plan_hz_a=0 plan_hz_b=0 hz=0.012 hz_a=1.5 hz_b=-1.125"
for c in $(seq 0 7); do for h in "bias0 2 $L hz=0.012 sigB=0.01" "bias10 2 $U hz=0.012 sigB=10" "planflat 1 $A $F" "planflat 4 $A $F"; do set -- $h; n=$1; K=$2; M=$3; shift 3
echo "[ -f $O/$n-$K-$c.ok ] || { python3 run.py $O/$n-$K-$c.part $c:213:8 $K 12 $M tag=$n off=500 $* && mv $O/$n-$K-$c.part $O/$n-$K-$c.jsonl && touch $O/$n-$K-$c.ok; }"; done; done | xargs -P 4 -I{} bash -c "{}"
