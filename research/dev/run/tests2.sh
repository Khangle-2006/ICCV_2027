#!/bin/bash
# tests2.sh S "SEEDS" "CORES" GB : the two added question tests on test images (PREREG 19/12/2026 18:58, b and c), one process per core: one click with two true answers (PartImageNet, 400 images),
# and the motion questions without undecided points (k1) with the share of undecided questions in the original run (k0, our rule only)
S=$1; C=$3; n=$(echo $C | wc -w); cd <HOME>; export CAP=256 BS=2 SEALED=open OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1; L=<LIGH_BIG>/log; mkdir -p $S/r5/exp/known_test; P="$S/gvenv/bin/python -I -B $S/r5/code/oncpu.py 1 $S/r5/code"
for s in $2; do bash $S/r5/exp/room.sh $4 3
  i=0; for c in $C; do (PART=$i/$n RES=$S/r5/exp/pin2 TAG=final_s$s WAYS=cut,mid,random,user,set taskset -c $c $P/pinpairs.py $S val 400 ask R_full_s$s final_s$s 3 > $L/two_s${s}_$i.txt 2>&1) & i=$((i+1)); done; wait; echo "two truths seed $s: $(ls $S/r5/exp/pin2/ask_motion_pin2val_final_s${s}_p*.npz 2>/dev/null | wc -l) of $n parts $(date +%H:%M:%S)"; grep -l Traceback $L/two_s${s}_*.txt
done
for s in $2; do for k in 1 0; do bash $S/r5/exp/room.sh $4 3; [ $k = 1 ] && W=cut,mid,random || W=cut
  i=0; for c in $C; do (PART=$i/$n KNOWN=$k MAX=500 RES=$S/r5/exp/known_test TAG=k${k}_s$s WAYS=$W taskset -c $c $P/askknown.py $S R_full_s$s final_s$s motion_test 3 500 > $L/known_test_s${s}_k${k}_$i.txt 2>&1) & i=$((i+1)); done; wait; echo "known points seed $s k$k: $(ls $S/r5/exp/known_test/ask_motion_test_k${k}_s${s}_p*.npz 2>/dev/null | wc -l) of $n parts $(date +%H:%M:%S)"; grep -l Traceback $L/known_test_s${s}_k${k}_*.txt
done; done
