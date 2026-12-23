#!/bin/bash
# bash r1.sh OUTDIR : validation on synthetic missions, then the common pool on the Yosemite incidents (SPEC_R1.md); 4 processes, finished parts are skipped
O=$1; mkdir -p $O/pool $O/tune $O/test; export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
M=gain,kn,cap@0.02,cap@0.05,cap@0.1,cap@0.15,cap@0.2,cap@0.3,cap@0.5,const@0.005,const@0.01,const@0.02,const@0.05,const@0.1,const@0.2,const@0.4,state@0,state@0.02,tmean@0,tmean@0.02,tcond@0,tcond@0.02,tsamp@0,tsamp@0.02
N=$M,state@0.005,state@0.05,tmean@0.005,tmean@0.05,tcond@0.005,tcond@0.05,price,pricec@0.02,sres@2.5,sres@5,sres@10,sres@15,surv0@0.5,surv0@0.7,surv0@0.8,surv0@0.9,level@0.05,level@0.1,level@0.2,level@0.4,rkopenp@5,rkopenp@10,rkopenp@15,rkopenp@20
job(){ echo "[ -f $1.ok ] || { rm -f $1.part; $2 $1.part $3 && mv $1.part $1.jsonl && touch $1.ok; }"; }
{ for a in $(seq 0 20 180); do job $O/tune/$a "python3 run_synth.py" "$a:$((a+20)) $N"; done
for a in $(seq 10000 20 10580); do job $O/test/$a "python3 run_synth.py" "$a:$((a+20)) $N reps=2"; done
for h in "uneven hz=0.012 hz_a=1.5 hz_b=-1.125" "high hz=0.012" "base hz=0.004" "none hz=0"; do for c in $(seq 0 15); do set -- $h; n=$1; shift
job $O/pool/$n-12-$c "python3 run_pool.py" "$c:213:16 1,2,4 12 $M tag=$n off=700 $*"; done; done; } | xargs -P 4 -I{} bash -c "{}"
