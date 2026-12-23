#!/bin/bash
# bash r1e.sh OUTDIR : constant prices scaled to each mission (SPEC_R1.md, section E)
O=$1; export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
N=""; for k in 0 0.1 0.2 0.3 0.5 0.75 1 1.5 2; do N=$N,constz@$k,constzc@$k; done
for k in 0.25 0.5 0.75 1 1.25 1.5 2; do N=$N,launch0@$k,launch2@$k; done; N=${N:1}
job(){ echo "[ -f $1.ok ] || { rm -f $1.part; $2 $1.part $3 && mv $1.part $1.jsonl && touch $1.ok; }"; }
{ for a in $(seq 0 20 180); do job $O/tune/e$a "python3 run_synth.py" "$a:$((a+20)) $N"; done
for a in $(seq 10000 20 10580); do job $O/test/e$a "python3 run_synth.py" "$a:$((a+20)) $N reps=2"; done
for h in "uneven hz=0.012 hz_a=1.5 hz_b=-1.125" "high hz=0.012" "base hz=0.004" "none hz=0"; do for c in $(seq 0 15); do set -- $h; n=$1; shift
job $O/pool/e$n-12-$c "python3 run_pool.py" "$c:213:16 1,2,4 12 $N tag=$n off=700 $*"; done; done; } | xargs -P 4 -I{} bash -c "{}"
