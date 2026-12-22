# usage: bash pick10.sh S SLOTS        PREREG 21/12/2026 00:47, item 1: the seven new seeds (3-9) as choosers of the masks of SAM ViT-B, SAM 2.1 L and UnSAMv2
# on SpelkeBench, FBMS, held-out motion and DAVIS-345: the frozen pick9.py once per seed and set, as soon as that seed's chain of the set is written (and a minute old).
# SLOTS processes at a time, one core each (idle cores taken at the start); every run gets a line in the log.
S=$1; N=${2:-6}; D=<LIGH_BIG>; L=$D/log/sealpick.txt; P=$D/sealed/pick; mkdir -p $S/r5/exp/pick10; cd <HOME>
CORES=($(python3 -I -B $S/r5/exp/freecores.py $N 3)); echo "cores ${CORES[@]}"
typeset -a PID; for i in $(seq 1 $N); do PID[$i]=0; done
todo=(); for s in 3 4 5 6 7 8 9; do for st in fbms_test davis345 motion_test spelke_all; do todo+=("$s:$st"); done; done
ready() { f=$P/chain_$2_final_s$1_p0.npz; [ -f $f ] && [ $(( $(date +%s) - $(stat -c %Y $f) )) -gt 60 ]; }
while [ ${#todo[@]} -gt 0 ]; do
  left=()
  for j in "${todo[@]}"; do
    s=${j%%:*}; st=${j#*:}
    if [ -f $P/value_${st}_unsamv2_final_s$s.npz ]; then echo "$j done before"; continue; fi
    slot=0; for i in $(seq 1 $N); do if [ ${PID[$i]} -eq 0 ] || ! kill -0 ${PID[$i]} 2>/dev/null; then slot=$i; break; fi; done
    if [ $slot -gt 0 ] && ready $s $st; then
      c=${CORES[$((slot - 1))]}
      ( echo "$(date '+%F %T') value_${st}_sam_b+sam21_l+unsamv2_final_s$s: start, CPU core $c (seeds 3-9 as choosers; PREREG 21/12 00:47 item 1)" >> $L
        THREADS=1 taskset -c $c env OPENBLAS_NUM_THREADS=1 $S/gvenv/bin/python -I -B $D/sealed_code_pick/pick9.py $P final_s$s $st sam_b sam21_l unsamv2 > $S/r5/exp/pick10/${st}_s$s.txt 2>&1 && r=done || r=FAILED
        echo "$(date '+%F %T') value_${st}_sam_b+sam21_l+unsamv2_final_s$s: $r $(tail -1 $S/r5/exp/pick10/${st}_s$s.txt | cut -c1-100)" >> $L ) &
      PID[$slot]=$!; echo "$(date +%H:%M) $j on core $c"
    else left+=("$j"); fi
  done
  todo=("${left[@]}"); [ ${#todo[@]} -gt 0 ] && sleep 30
done
wait; echo "all done $(date +%H:%M)"; grep -c "seeds 3-9 as choosers" $L; grep "value_.*sam_b+sam21_l+unsamv2_final_s[3-9]: FAILED" $L | head
