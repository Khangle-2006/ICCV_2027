# usage: bash refit21_chain.sh S TOKJOB_OUTPUT
# When SAM 2.1's score-head inputs exist on all nine test sets: refit its head on all sets (same training as the dev run),
# check that the development results are byte-identical to the dev-only run, then score the rules once on the nine test sets (predictions: PREREG 21/12 05:20).
S=$1; TJ=$2; D=<LIGH_BIG>; L=$D/log/sealpick.txt; O=$S/r5/exp/refit/out
until grep -q "cocopan sam21_l\|Traceback\|Error" $TJ; do sleep 30; done
grep "cocopan sam21_l\|Traceback\|Error" $TJ | tail -2 | cut -c1-200
grep -q "cocopan sam21_l" $TJ || { echo "token job failed"; exit 1; }
sleep 5; ls $S/r5/exp/refit/tok_*_sam21_l_p0.npz | wc -l
cd <HOME>
C=$(python3 -I -B $S/r5/exp/freecores.py 4 2 | tr " " ","); echo "cores $C, refit start $(date +%H:%M)"
THREADS=4 OPENBLAS_NUM_THREADS=1 taskset -c $C $S/gvenv/bin/python -I -B $S/r5/code/sam_refit.py $S sam21_l $S/r5/exp/refit $O/refit_sam21_l_all.npz > $O/refit_sam21_l_all.txt 2>&1 || { echo "refit failed"; tail -5 $O/refit_sam21_l_all.txt; exit 1; }
tail -3 $O/refit_sam21_l_all.txt | cut -c1-250
OPENBLAS_NUM_THREADS=1 taskset -c $C $S/gvenv/bin/python -I -B $S/r5/code/refit_combo.py $S $S/r5/exp/prop $D/sealed/pick $O/refit_sam21_l_all.npz sam21_l $D/out/combo_sam21_l.json $O/refitcombo_sam21_l_dev_check3.json spelke_dev,coco_dev,davis_train > $O/refitcombo_sam21_l_dev_check3.txt 2>&1
cmp $O/refitcombo_sam21_l_dev.json $O/refitcombo_sam21_l_dev_check3.json && echo "dev results identical to the dev-only run" || { echo "DEV RESULTS DIFFER: test not scored"; exit 1; }
echo "$(date '+%Y-%m-%d %H:%M:%S') refitcombo_sam21_l: refit_combo.py on nine test sets, once (predictions PREREG 05:20): start" >> $L
OPENBLAS_NUM_THREADS=1 taskset -c $C $S/gvenv/bin/python -I -B $S/r5/code/refit_combo.py $S $S/r5/exp/prop $D/sealed/pick $O/refit_sam21_l_all.npz sam21_l $D/out/combo_sam21_l.json $D/out/refitcombo_sam21_l.json spelke_dev,coco_dev,davis_train spelke_all,fbms_test,motion_test,davis345,cocopan,grabcut,berkeley,sbd,pin_val > $O/refitcombo_sam21_l_test.txt 2>&1
r=$?; echo "$(date '+%Y-%m-%d %H:%M:%S') refitcombo_sam21_l: refit_combo.py on nine test sets, once (predictions PREREG 05:20), exit $r" >> $L
cut -c1-400 $O/refitcombo_sam21_l_test.txt; date +%H:%M
