#!/bin/bash
# bash extra2.sh OUTDIR : methods added after the second review (same incidents, hazard fields and random numbers); 4 processes
O=$1; mkdir -p $O; export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
M=rkeyp@2.5,rkeyp@5,rkeyp@10,rkeyp@15,rkopenp@5,rkopenp@10,rkopenp@15,rkopenp@20,level@0.02,smix@2.5,smix@5,smix@10,smix@15,state@0,state@0.005,state@0.02,state@0.05
for c in $(seq 0 15); do for t in 12 6; do for h in "base hz=0.004" "high hz=0.012" "uneven hz=0.012 hz_a=1.5 hz_b=-1.125" "none hz=0"; do set -- $h; n=$1; shift
echo "[ -f $O/$n-$t-$c.ok ] || { python3 run.py $O/$n-$t-$c.part $c:213:16 1,2,4 $t $M tag=$n off=400 $* && mv $O/$n-$t-$c.part $O/$n-$t-$c.jsonl && touch $O/$n-$t-$c.ok; }"; done; done; done | xargs -P 4 -I{} bash -c "{}"
