#!/bin/bash
# questions about the masks of another system, TEST sets, once: frozen code (sealed_code_pick), marks .started, results in sealed/pick
# askmask_test.sh S "SETS" MODEL FIRST COUNT "SEEDS" "CORES"
S=$1; D=<LIGH_BIG>; F=$D/sealed_code_pick; P=$D/sealed/pick; L=$D/log; n=$(echo $7 | wc -w); cd <HOME>
(cd $F && sha256sum -c --quiet SHA256 2>&1 | head -3)
for st in $2; do for s in $6; do tag=final_s$s; m=$P/askmask_${st}_$3$4_$tag.started; [ -f $m ] && { echo "$m exists, skipped"; continue; }
  date "+%F %T" > $m; i=0; X=1000000000; [ $st = cocopan ] && X=400
  for c in $(echo $7); do MAX=$X SEALED=open taskset -c $c env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 $S/gvenv/bin/python -I -B $F/askmask.py $S $P $tag $st $3 $4 $5 $i $n > $L/askmask_${st}_$3$4_${tag}_p$i.txt 2>&1 & i=$((i+1)); done; wait
  if grep -l Traceback $L/askmask_${st}_$3$4_${tag}_p*.txt; then echo "$st $3$4 $tag FAILED"; else echo "$(date "+%F %T") $st $3$4 $tag done"; fi
done; done
