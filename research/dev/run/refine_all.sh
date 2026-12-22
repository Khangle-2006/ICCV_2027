#!/bin/bash
# usage: refine_all.sh SET SEED NPARTS FIRSTCPU CONFIGS
S=<WORK>
for p in $(seq 0 $(($3-1))); do $S/r4/cpy $(($4+p)) 1 $S/r5/code/refine.py $S $1 $2 $p $3 "$5" > $S/r5/log_ref_$1_$p.txt 2>&1 & done; wait
$S/venv/bin/python -I -B - $S $1 $3 <<'PY'
import sys, numpy as np
S, st, n = sys.argv[1], sys.argv[2], int(sys.argv[3]); F = [np.load(f'{S}/r5/ref_{st}_{p}.npz') for p in range(n)]; r = np.concatenate([f['r'] for f in F]); print(st, len(r), ' '.join(f'| {a}: {b:.4f}' for a, b in zip(F[0]['names'], r.mean(0))))
PY
