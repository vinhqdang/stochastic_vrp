#!/bin/bash
# bash r1d.sh OUTDIR : post hoc wider grids of the whole methods on the synthetic missions (see the end of SPEC_R1.md)
O=$1; export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
N=rkopenp@25,rkopenp@30,rkopenp@40,rkeyp@5,rkeyp@10,rkeyp@15,rkeyp@20,rkeyp@30,sres@20,sres@30,surv0@0.95,surv0@0.98
for r in surv5 surv surv15; do for b in 0.7 0.8 0.9 0.95 0.98; do N=$N,$r@$b; done; done
job(){ echo "[ -f $1.ok ] || { rm -f $1.part; $2 $1.part $3 && mv $1.part $1.jsonl && touch $1.ok; }"; }
{ for a in $(seq 0 20 180); do job $O/tune/d$a "python3 run_synth.py" "$a:$((a+20)) $N"; done
for a in $(seq 10000 20 10580); do job $O/test/d$a "python3 run_synth.py" "$a:$((a+20)) $N reps=2"; done; } | xargs -P 4 -I{} bash -c "{}"
