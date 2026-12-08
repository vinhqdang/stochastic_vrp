#!/bin/bash
# Usage: run_r2_all.sh VARIANT DAYSTEP [extra args of run_r2_snapshots.py]   (4 parallel jobs; logs in manuscript_results/r2/logs)
# Output files manuscript_results/r2/e4/VARIANT_CITY_I.csv; completed files are skipped (resumable).
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1
V=$1; STEP=$2; shift 2
mkdir -p manuscript_results/r2/e4 manuscript_results/r2/logs
jobs=""
for spec in "hz 0 08-01 08-31" "hz 1 09-01 09-30" "hz 2 10-01 10-31" "cq 0 08-01 08-31" "cq 1 09-01 09-30" "cq 2 10-01 10-31" \
            "sh 0 08-01 08-31" "sh 1 09-01 09-30" "sh 2 10-01 10-31" "yt 0 08-01 09-15" "yt 1 09-16 10-31" "jl 0 08-01 10-31"; do
  set -- $spec "$@"
  jobs+="$1 $2 $3 $4"$'\n'
  shift 4
done
echo "$jobs" | grep . | xargs -P 4 -L 1 bash -c '
  c=$0; i=$1; f=$2; l=$3
  out=manuscript_results/r2/e4/'"$V"'_${c}_${i}.csv
  [ -f $out.done ] && exit 0
  python run_r2_snapshots.py --csv ../pickcast/code/data_cache/pickup_$c.csv --city $c --variant '"$V"' --day-step '"$STEP"' \
     --first $f --last $l --output $out '"$*"' > manuscript_results/r2/logs/'"$V"'_${c}_${i}.log 2>&1 && touch $out.done
'
