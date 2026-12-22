#!/bin/bash
# bash level.sh OUTDIR : the per-flight risk level, same missions as main.sh
O=$1; mkdir -p $O; export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
M=level@0.05,level@0.1,level@0.2
for c in $(seq 0 15); do for t in 6 12; do for h in "base hz=0.004" "high hz=0.012" "uneven hz=0.012 hz_a=1.5 hz_b=-1.125" "none hz=0"; do set -- $h; n=$1; shift
echo "[ -f $O/$n-$t-$c.ok ] || { python3 run.py $O/$n-$t-$c.part $c:213:16 1,2,4 $t $M tag=$n off=100 $* && mv $O/$n-$t-$c.part $O/$n-$t-$c.jsonl && touch $O/$n-$t-$c.ok; }"; done; done; done | xargs -P 4 -I{} bash -c "{}"
