#!/bin/bash
# sealclassic.sh S CPUS SET [part n] : the six classical stops of the untrained chain on a test set, once, from a frozen copy of the code, with a mark set before the run
S=$1; C=$2; st=$3; p=${4:-0}; n=${5:-1}; D=<LIGH_BIG>; N=$D/sealed_code_classic; cd <HOME>; export CAP=256 RES=$D/sealed/classic SEALED=open; mkdir -p $RES
until [ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 1) -gt ${NEED:-2600} ]; do sleep 4; done
( set -o noclobber; date '+%F %T' > $RES/classic_${st}_p$p.started ) || { echo "$st $p was started before"; exit 1; }
t=$SECONDS; FRAC=${FRAC:-.14} $S/r4/gpy $C $N/stops_classic.py $S fx_s0 $st $p $n > $D/log/classic_${st}_p$p.txt 2>&1 && r=done || r=FAILED
echo "$(date '+%F %T') classic_$st $p/$n: $r, GPU, $((SECONDS - t))s | $(grep pokes $D/log/classic_${st}_p$p.txt | tail -1 | cut -c1-300)" | tee -a $D/log/sealpick.txt
