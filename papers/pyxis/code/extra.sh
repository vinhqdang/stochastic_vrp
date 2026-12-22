#!/bin/bash
# bash extra.sh OUTDIR : methods added to the main experiment after a review (same incidents, hazard fields and random numbers); 4 processes
O=$1; mkdir -p $O; export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
M=level@0.4,level@0.7,const@0,const@0.005,surv@0.1,surv@0.3,surv5@0.1,surv5@0.3,surv2@0.3,surv2@0.5,surv2@0.7,surv2@0.9,rkey@0,rkopen@0,reserve@0,mix@0,sres@0,sres@2.5,sres@5,sres@10,sres@15,even,closed
for c in $(seq 0 15); do for t in 12 6; do for h in "base hz=0.004" "high hz=0.012" "uneven hz=0.012 hz_a=1.5 hz_b=-1.125" "none hz=0"; do set -- $h; n=$1; shift
echo "[ -f $O/$n-$t-$c.ok ] || { python3 run.py $O/$n-$t-$c.part $c:213:16 1,2,4 $t $M tag=$n off=400 $* && mv $O/$n-$t-$c.part $O/$n-$t-$c.jsonl && touch $O/$n-$t-$c.ok; }"; done; done; done | xargs -P 4 -I{} bash -c "{}"
