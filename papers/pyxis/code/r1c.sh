#!/bin/bash
# bash r1c.sh OUTDIR : discretisation of the price table (run_table.py), 16 parts
O=$1/table; mkdir -p $O; export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
for c in $(seq 0 15); do echo "[ -f $O/$c.ok ] || { rm -f $O/$c.part; python3 run_table.py $O/$c.part $c:213:16 && mv $O/$c.part $O/$c.jsonl && touch $O/$c.ok; }"; done | xargs -P 4 -I{} bash -c "{}"
