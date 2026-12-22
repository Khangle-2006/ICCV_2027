#!/bin/bash
# prop_dev.sh S CPUS MODELS SETS : masks of other systems on the practice sets, one after the other (GPU 1, at most 3.2 GB)
S=$1; C=$2; cd <HOME>; export RES=$S/r5/exp/prop FRAC=${FRAC:-.2}
for m in $3; do for d in $4; do st=${d%:*}; [ -f $RES/prop_${st}_${m}_p0.npz ] && continue
  until [ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 1) -gt ${NEED:-2300} ]; do sleep 4; done
  MAX=${d#*:} $S/r4/gpy $C $S/r5/code/prop2.py $S $m $st > $RES/log_prop_${st}_$m.txt 2>&1 || echo "FAILED $m $st"; grep -v -i "warn" $RES/log_prop_${st}_$m.txt | tail -1 | cut -c1-900; done; done
