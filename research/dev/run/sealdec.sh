#!/bin/bash
# sealdec.sh S CPUS SEED SET... : the twelve masks of the mask decoder on a test set, once, from the frozen copy of the code, with a mark set before the run and a line in the log
S=$1; C=$2; s=$3; shift 3; D=<LIGH_BIG>; N=$D/sealed_code_dec; cd <HOME>; export CAP=256 RES=$D/sealed/pick SEALED=open BS=${BS:-6}; unset TAG MAX PART LOOKS TAU DOUBT CAPG
for st in "$@"; do
  [ -f $RES/prop_${st}_dec_s${s}_p0.npz ] && { echo "$st $s done before"; continue; }
  until [ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 1) -gt ${NEED:-3300} ]; do sleep 4; done
  ( set -o noclobber; date '+%F %T' > $RES/prop_${st}_dec_s$s.started ) || { echo "$st $s was started before"; continue; }
  t=$SECONDS; FRAC=${FRAC:-.17} $S/r4/gpy $C $N/decprop.py $S dec_s$s $st > $D/log/sealdec_${st}_s$s.txt 2>&1 && r=done || r=FAILED
  echo "$(date '+%F %T') prop_${st}_dec_s$s: $r, GPU, $((SECONDS - t))s | $(grep pokes $D/log/sealdec_${st}_s$s.txt | tail -1 | cut -c1-300)" | tee -a $D/log/sealpick.txt; done
