#!/bin/sh
# TEMPO revision experiments (run from svrpspd_wdro/). Log: results/tempo_pool/r1_chain.log
set -e
SUB=fixed,route,full,zone,hier_eb,known
for f in Dethloff SalhiNagy City; do
  python3 scripts/tempo_r1_eval.py fam=$f scen=divvy tag=_divvy
done
for lat in 0 0.1 0.25; do for f in Dethloff SalhiNagy City; do
  python3 scripts/tempo_r1_eval.py fam=$f scen=divvy timing=async lat=$lat pols=$SUB tag=_divvy_async$lat
done; done
for lat in 0 0.1 0.25; do for f in Dethloff SalhiNagy City; do
  python3 scripts/tempo_r1_eval.py fam=$f scen=mixed timing=async lat=$lat pols=$SUB tag=_async$lat
done; done
for f in Dethloff SalhiNagy City; do
  python3 scripts/tempo_r1_eval.py fam=$f scen=mixed timing=async lat=0.1 rah=1 pols=$SUB tag=_async0.1_rah
done
for f in Dethloff SalhiNagy City; do
  python3 scripts/tempo_r1_eval.py fam=$f scen=histvar,histmean,gp,pdcorr tag=_ext
done
for f in Dethloff SalhiNagy City; do
  python3 scripts/tempo_r1_eval.py fam=$f scen=city,mixed,zone,drift,delfactor,heavytail,cvmis,wrongzone tag=_base
done
python3 scripts/tempo_r1_theory.py n_days=2000 workers=4
echo CHAIN_DONE
