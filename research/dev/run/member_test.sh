#!/bin/bash
# member_test.sh S "SETS" "CORES" : the belief test (PREREG 19/12/2026 18:58 a) from the stored test chains, frozen code, every seed there is; then the summary of all sets that exist -> OUT/member.json
S=$1; D=<LIGH_BIG>; C=($3); cd <HOME>; export RES=$D/sealed/pick SEALED=open OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1; i=0
for st in $2; do for s in 0 1 2; do
  ls $RES/chain_${st}_final_s${s}_p*.npz > /dev/null 2>&1 || continue
  sub=""; nm=$st; m=1000000000; [ $st = spelke_all ] && sub=new && nm=spelke; { [ $st = cocopan ] || [ $st = pin_val ]; } && m=400
  [ -f $RES/member_${nm}_final_s${s}_p0.npz ] && continue
  MAX=$m taskset -c ${C[$((i % ${#C[@]}))]} $S/gvenv/bin/python -I -B $D/sealed_code_pick/member_chain.py $S $RES final_s$s $st $sub > $D/log/member_test_${st}_s$s.txt 2>&1 & i=$((i+1)); [ $((i % ${#C[@]})) = 0 ] && wait
done; done; wait; grep -l Traceback $D/log/member_test_*.txt
L=""; for nm in spelke motion_test fbms_test davis345 cocopan pin_val; do [ -f $RES/member_${nm}_final_s2_p0.npz ] && L="$L $nm"; done
taskset -c ${C[0]} $S/gvenv/bin/python -I -B $D/sealed_code_pick/member_sum.py $RES $D/out/member.json final_s0,final_s1,final_s2 $L 2>&1 | grep -v -i warn
