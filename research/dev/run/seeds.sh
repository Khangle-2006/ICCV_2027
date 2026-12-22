#!/bin/bash
# seeds.sh S CPUS seed... : further seeds of the locked recipe (stage one, stage two, final_sN.pt), one after the other on GPU 1
S=$1; C=$2; shift 2; D=<LIGH_BIG>; L=$D/log; O=$D/out; cd <HOME>
for s in "$@"; do
  if [ ! -f $O/R_full_s$s.done ]; then CAP=256 $S/r4/gpy $C $S/r5/code/train9.py $S "R_full:extra=1,share=1,clicks=3,cp=.4,lam=0" --backbone dinov3_sp --extra 5+8 --beta 25 --steps 2400 --ev 2400 --frac .12 --seed $s > $L/R_full_s$s.txt 2>&1 && date > $O/R_full_s$s.done || { echo "seed $s stage one FAILED"; continue; }; fi
  CAP=256 FRAC=.42 $S/r4/gpy $C $S/r5/code/stage9.py $S R_full_s$s $s A_s$s "full:loss=focus,lam=0,two=0,wi=0" > $L/A_s$s.txt 2>&1 && cp $O/A_s${s}_full.pt $O/final_s$s.pt && echo "seed $s $(date +%H:%M) $(grep -h 'full' $L/A_s$s.txt | tail -1 | cut -c1-240)" || echo "seed $s stage two FAILED"
done
