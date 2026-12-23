#!/bin/bash
# bash r2.sh OUTDIR : skipped slots in the main experiment and the wide candidate pool on synthetic missions (SPEC_R1.md, section F); 4 processes, finished parts are skipped
O=$1; mkdir -p $O/skip $O/wtune $O/wtest; export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
N=kn,tcond@0,tcond@0.02; for d in 0.005 0.01 0.02 0.05 0.1 0.15 0.2 0.3 0.5; do N=$N,cap@$d; done; for w in 0 0.005 0.01 0.02 0.05 0.1 0.2 0.4; do N=$N,const@$w; done
for k in 0 0.1 0.2 0.3 0.5 0.75 1 1.5 2; do N=$N,constz@$k,constzc@$k; done; for k in 0.25 0.5 0.75 1 1.25 1.5 2; do N=$N,launch0@$k,launch2@$k; done
job(){ echo "[ -f $1.ok ] || { rm -f $1.part; $2 $1.part $3 && mv $1.part $1.jsonl && touch $1.ok; }"; }
{ for a in $(seq 0 10 190); do job $O/wtune/$a "python3 run_synth.py" "$a:$((a+10)) $N pool=wide"; done
for a in $(seq 10000 10 10290); do job $O/wtest/$a "python3 run_synth.py" "$a:$((a+10)) $N reps=2 pool=wide"; done
for c in $(seq 0 15); do for t in 12 6; do for h in "base hz=0.004" "high hz=0.012" "uneven hz=0.012 hz_a=1.5 hz_b=-1.125" "none hz=0"; do set -- $h; n=$1; shift
job $O/skip/$n-$t-$c "python3 run.py" "$c:213:16 1,2,4 $t prices@0,prices@0.02 tag=$n off=400 $*"; done; done; done; } | xargs -P 4 -I{} bash -c "{}"
