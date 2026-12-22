# usage: bash decstop_run.sh S SET   (frozen pick9 on the decoder's masks, seeds 0-2, logged)
S=$1; st=$2
cd <HOME>
D=<LIGH_BIG>; L=$D/log/sealpick.txt
CS=($(python3 -I -B $S/r5/exp/freecores.py 3 2)); echo "cores ${CS[@]}"
i=0   # bash arrays count from 0
for s in 0 1 2; do
  c=${CS[$i]}; i=$((i+1))
  (echo "$(date '+%F %T') value_${st}_dec_s${s}_final_s${s}: start, CPU core $c (decoder draws, LIGH stops; PREREG 21/12 00:59)" >> $L
   THREADS=1 taskset -c $c env OPENBLAS_NUM_THREADS=1 $S/gvenv/bin/python -I -B $D/sealed_code_pick/pick9.py $D/sealed/pick final_s$s $st dec_s$s > $S/r5/exp/decstop_${st}_s$s.txt 2>&1
   echo "$(date '+%F %T') value_${st}_dec_s${s}_final_s${s}: done $(tail -1 $S/r5/exp/decstop_${st}_s$s.txt | cut -c1-120)" >> $L) &
done
wait
grep "value_${st}_dec_s.*final" $L | tail -6 | cut -c1-250
