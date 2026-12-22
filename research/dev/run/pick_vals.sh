#!/bin/bash
# pick_vals.sh S "SETS" "MODELS" "CORES" : values of the other systems' masks under our beliefs (frozen code), one process per belief, then the summary of everything there is -> OUT/stop.json, OUT/nestmask.json
S=$1; D=<LIGH_BIG>; P=$D/sealed/pick; C=$D/sealed_code_pick; cd <HOME>; set -- "$1" "$2" "$3" $4; SETS=$2; MODELS=$3; shift 3; CORES=("$@"); export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 THREADS=1
for st in $SETS; do
  i=0; for t in final_s0 final_s1 final_s2 growth dec_s0 dec_s1 dec_s2; do
    ls $P/chain_${st}_${t}_p*.npz > /dev/null 2>&1 || continue
    m=""; for q in $MODELS; do ls $P/prop_${st}_${q}_p*.npz > /dev/null 2>&1 && [ ! -f $P/value_${st}_${q}_${t}.npz ] && m="$m $q"; done; [ -z "$m" ] && continue
    taskset -c ${CORES[$((i % ${#CORES[@]}))]} $S/gvenv/bin/python -I -B $C/pick9.py $P $t $st $(echo $m) & i=$((i+1)); [ $((i % ${#CORES[@]})) = 0 ] && wait
  done; wait
done
d=""; for s in 0 1 2; do ls $P/value_*_dec_s$s.npz > /dev/null 2>&1 && d="$d${d:++}dec_s$s"; done
S=$S ADD=1 taskset -c ${CORES[0]} $S/gvenv/bin/python -I -B $C/pick_sum.py $P $D/out/stop.json final_s0,final_s1,final_s2 "growth=growth${d:+,dec=$d}" $(echo $MODELS | tr ' ' ',') $SETS
