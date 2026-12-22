#!/bin/bash
# chain_dev.sh S CPUS "KIND|MODEL|TAG ..." SETS : our belief and answers on the practice sets
S=$1; C=$2; cd <HOME>; export CAP=256 RES=$S/r5/exp/prop FRAC=${FRAC:-.1} BS=${BS:-6}
for d in $4; do st=${d%:*}; for k in $3; do IFS='|' read kind model tag <<< "$k"; [ -f $RES/chain_${st}_${tag}_p0.npz ] && continue
  until [ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 1) -gt ${NEED:-1500} ]; do sleep 4; done
  MAX=${d#*:} TAG=$tag $S/r4/gpy $C $S/r5/code/chain9.py $S $kind $model $st > $RES/log_chain_${st}_$tag.txt 2>&1 || echo "FAILED $tag $st"; grep -v -i "warn\|hugg" $RES/log_chain_${st}_$tag.txt | tail -1 | cut -c1-400; done; done
