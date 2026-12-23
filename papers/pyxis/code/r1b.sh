#!/bin/bash
# bash r1b.sh OUTDIR : lower ends of the grids for the synthetic missions, same seeds as r1.sh
O=$1; export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1; N=const@0,level@0.02,sres@0,surv0@0.3,rkopenp@2.5
job(){ echo "[ -f $1.ok ] || { rm -f $1.part; $2 $1.part $3 && mv $1.part $1.jsonl && touch $1.ok; }"; }
{ for a in $(seq 0 20 180); do job $O/tune/b$a "python3 run_synth.py" "$a:$((a+20)) $N"; done
for a in $(seq 10000 20 10580); do job $O/test/b$a "python3 run_synth.py" "$a:$((a+20)) $N reps=2"; done; } | xargs -P 4 -I{} bash -c "{}"
