#!/bin/bash
# bash pool.sh OUTDIR [PROCESSES] : all policies choose from one candidate pool (SPEC_R1.md, section A); resumable by chunk
O=$1; mkdir -p $O; export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
M=gain,kn,cap@0.02,cap@0.05,cap@0.1,cap@0.15,cap@0.2,cap@0.3,cap@0.5,const@0.005,const@0.01,const@0.02,const@0.05,const@0.1,const@0.2,const@0.4,state@0,state@0.02,tmean@0,tmean@0.02,tcond@0,tcond@0.02,tsamp@0,tsamp@0.02
for h in "uneven hz=0.012 hz_a=1.5 hz_b=-1.125" "high hz=0.012" "base hz=0.004" "none hz=0"; do for t in 12 6; do for c in $(seq 0 15); do set -- $h; n=$1; shift
echo "[ -f $O/$n-$t-$c.ok ] || { rm -f $O/$n-$t-$c.part; python3 run_pool.py $O/$n-$t-$c.part $c:213:16 1,2,4 $t $M tag=$n off=700 $* && mv $O/$n-$t-$c.part $O/$n-$t-$c.jsonl && touch $O/$n-$t-$c.ok; }"; done; done; done | xargs -P ${P:-3} -I{} bash -c "{}"
