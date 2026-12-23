#!/bin/bash
# bash extra5.sh OUTDIR FLATDIR : values above the grids of the alternatives, which some tunings had reached (survival bound with a reserve of 15%, larger reserves, constant price 0.4); main experiment and, in FLATDIR, the wrong hazard map; 4 processes
O=$1; W=$2; mkdir -p $O $W; export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
M=surv15@0.1,surv15@0.3,surv15@0.5,surv15@0.6,surv15@0.7,surv15@0.8,surv15@0.9,surv15@0.95,rkopenp@25,rkeyp@20,reserve@20,sres@20,const@0.4
{ for c in $(seq 0 15); do for t in 12 6; do for h in "base hz=0.004" "high hz=0.012" "uneven hz=0.012 hz_a=1.5 hz_b=-1.125" "none hz=0"; do set -- $h; n=$1; shift
echo "[ -f $O/$n-$t-$c.ok ] || { rm -f $O/$n-$t-$c.part; python3 run.py $O/$n-$t-$c.part $c:213:16 1,2,4 $t $M tag=$n off=400 $* && mv $O/$n-$t-$c.part $O/$n-$t-$c.jsonl && touch $O/$n-$t-$c.ok; }"; done; done
echo "[ -f $W/flat5-$c.ok ] || { rm -f $W/flat5-$c.part; python3 run.py $W/flat5-$c.part $c:213:16 1,2,4 12 $M tag=flat off=400 hz=0.012 hz_a=1.5 hz_b=-1.125 plan_hz_a=0 plan_hz_b=0 && mv $W/flat5-$c.part $W/flat5-$c.jsonl && touch $W/flat5-$c.ok; }"; done; } | xargs -P 4 -I{} bash -c "{}"
