#!/bin/bash
# sealed evaluation of one locked model:  seal.sh READER STAGE2 TAG CPUS set...      (sets: spelke fbms clicks cocopan pin pinpub sbd motion ask)
S=<WORK>; D=<LIGH_BIG>; L=$D/log; K=$D/sealed_code; export RES=$D/sealed; mkdir -p $RES; cd <HOME>
[ -d $K ] || { cp -r $S/r5/code $K && (cd $K && sha256sum *.py *.sh <ROUND4>/research/*.py > SHA256) && chmod -R a-w $K; }          # one frozen copy for every set, seed and control
h() { [ -f $1 ] && sha256sum < $1 | cut -c1-12 || echo none; }
R=$1; G=$2; export TAG=$3; C=$4; shift 4; export SEALED=open FRAC=.4 CAP=${CAP:-0} CAPG=${CAPG:-0}; run() { $S/r4/gpy $C "$@" 2>&1 | grep --line-buffered -v -i "warn\|hugg\|^ *[0-9]*/[0-9]* " >> $L/seal_$TAG.txt; }
once() { [ -e $RES/$1_${TAG}_p0.npz ] && { echo "$1 $TAG: already scored"; return 1; }; echo "$(date -Is) $1 reader=$R:$(h $D/out/$R.pt) stage2=$G:$(h $D/out/$G.pt) CAP=$CAP:$CAPG code=$(h $K/SHA256)" >> $L/seal_$TAG.txt; }
for s in "$@"; do
  case $s in
    spelke) once off_all && run $K/official.py $S $R $G all;;
    fbms) once one_fbms_test && run $K/score9.py $S $R $G fbms_test;;
    clicks) for d in grabcut berkeley davis345; do once noc_$d && run $K/noc.py $S $R $G $d 20; done;;
    cocopan) once one_cocopan && M=6 MAX=400 run $K/score9.py $S $R $G cocopan;;
    pin) once one_pin_val && M=10 MAX=400 run $K/score9.py $S $R $G pin_val;;
    sbd) once noc_sbd && run $K/noc.py $S $R $G sbd 20 500;;
    motion) once one_motion_test && run $K/score9.py $S $R $G motion_test;;
    ask) for d in spelke:120 motion_test:500 davis345:345; do once ask_${d%:*} && WAYS=cut,half,random,user,set run $K/ask9.py $S $R $G ${d%:*} 3 ${d#*:}; done;;
    pinpub) once one_pinpub_val && M=10 MAX=400 run $K/score9.py $S $R $G pinpub_val;;
  esac
done
