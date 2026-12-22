#!/bin/bash
# sandbox: no network, uid nobody, empty environment, private work dir ($1), limits
exec unshare -n setpriv --reuid=65534 --regid=65534 --clear-groups --no-new-privs env -i PATH=/usr/bin:/bin HOME=/tmp MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
 bash -c 'ulimit -v 2000000 -t 8 -f 20000 -u 400; cd "$1" && exec timeout -k 1 10 "$2" -I t.py' _ "$1" "$2"
