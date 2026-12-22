#!/bin/bash
# decprop_dev.sh S SEED CPUS "SET:MAX ..." : the twelve masks of the mask decoder on the development sets, then their value under the belief of the method with the same seed
S=$1; s=$2; C=$3; cd <HOME>; export CAP=256 RES=$S/r5/exp/prop
for d in $4; do st=${d%:*}; [ -f $RES/prop_${st}_dec_s${s}_p0.npz ] && continue
  until [ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 1) -gt 3300 ]; do sleep 4; done
  MAX=${d#*:} FRAC=${FRAC:-.17} BS=6 $S/r4/gpy $C $S/r5/code/decprop.py $S dec_s$s $st > $RES/log_decprop_${st}_s$s.txt 2>&1 || echo "FAILED $st"; grep -v -i "warn\|hugg" $RES/log_decprop_${st}_s$s.txt | tail -1 | cut -c1-400; done
