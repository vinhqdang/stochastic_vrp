#!/bin/bash
# bash main.sh OUTDIR : main experiment, 4 processes, resumable by chunk
O=$1; mkdir -p $O; export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
M=price,budget,const@0.02,const@0.05,const@0.1,const@0.2,surv@0.7,surv@0.8,surv@0.9,surv@0.95,surv@0.98,rkey@5,rkey@10,rkey@15,rkey@20,rkopen@0,rkopen@5,rkopen@10,reserve@5,reserve@10,reserve@15,reserve@20,mix@5,mix@10,mix@15,rkmix@5,rkmix@10,rkmix@15
for c in $(seq 0 15); do for t in 6 12; do for h in "base hz=0.004" "high hz=0.012" "uneven hz=0.012 hz_a=1.5 hz_b=-1.125" "none hz=0"; do set -- $h; n=$1; shift
echo "[ -f $O/$n-$t-$c.ok ] || { python3 run.py $O/$n-$t-$c.part $c:213:16 1,2,4 $t $M tag=$n off=100 $* && mv $O/$n-$t-$c.part $O/$n-$t-$c.jsonl && touch $O/$n-$t-$c.ok; }"; done; done; done | xargs -P 4 -I{} bash -c "{}"
