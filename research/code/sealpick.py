"""Who sets the stop, on the test sets: every run once, from the frozen copy of the code, with a mark that is set before the run starts, and a line in the log.
usage: sealpick.py S CPUS prop MODEL SET...                           masks of another system for one click (prop2.py)
       sealpick.py S CPUS multi "KIND|MODEL|TAG;KIND|MODEL|TAG" SET...    beliefs and plain answers of ours / of the controls (chain9m.py, one backbone pass for all)
env NEED (MiB that must be free on the GPU), FRAC, BS; CORES="40 41 42": on the processor instead (32 bit), one process per core, each with its part of the set. DRY=1 prints the commands only."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import HERE, ROOT, BIG
import sys, os, subprocess, time, glob; S, cpus, what = sys.argv[1:4]; D = BIG; CODE, OUT, LOG = D + '/sealed_code_pick', D + '/sealed/pick', D + '/log/sealpick.txt'; LIMIT = dict(cocopan=400, pin_val=400, sbd=500); os.makedirs(OUT, exist_ok=True); CORES = os.environ.get('CORES', '').split()


def free(): return int(subprocess.run('nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 1'.split(), capture_output=True, text=True).stdout.split()[0])


def say(t):
    t = time.strftime('%Y-%m-%d %H:%M:%S ') + t; print(t, flush=True); open(LOG, 'a').write(t + '\n')


spec = sys.argv[4]; sets = sys.argv[5:]
if what == 'prop': names = lambda st: [f'prop_{st}_{spec}']; need, frac = 3300, '.2'
else: JOBS = spec.split(';'); assert what == 'multi' and all(j.count('|') == 2 for j in JOBS); names = lambda st: [f'chain_{st}_{j.split("|")[2]}' for j in JOBS]; need, frac = 2900, '.15'
need, frac = int(os.environ.get('NEED', need)), os.environ.get('FRAC', frac)
for st in sets:
    ns = names(st); parts = len(CORES) or 1; env = dict(os.environ, SEALED='open', RES=OUT, CAP='256', FRAC=frac, BS=os.environ.get('BS', '2' if CORES else '6')); [env.pop(k, None) for k in ('TAG', 'MAX', 'PART', 'LOOKS', 'TAU', 'DOUBT', 'CAPG')]
    if st in LIMIT: env['MAX'] = str(LIMIT[st])
    if CORES: env.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', DEVICE='cpu')
    cmds = []
    for i in range(parts):
        a = ['prop2.py', S, spec, st, *([str(i), str(parts)] if parts > 1 else [])] if what == 'prop' else ['chain9m.py', S, st, *JOBS]; a[0] = CODE + '/' + a[0]
        cmds.append((['taskset', '-c', CORES[i], S + '/gvenv/bin/python', '-I', '-B', CODE + '/oncpu.py', '1', *a] if CORES else [S + '/r4/gpy', cpus, *a], dict(env, PART=f'{i}/{parts}')))
    if os.environ.get('DRY'): print(ns, parts, {k: env[k] for k in ('MAX', 'FRAC', 'BS') if k in env}, ' '.join(os.path.basename(x) for x in cmds[-1][0]), cmds[-1][1]['PART']); continue
    todo = [n for n in ns if not glob.glob(f'{OUT}/{n}_p*.npz')]
    if not todo: print(ns, 'done before'); continue
    assert todo == ns, f'only some are missing: {todo}'
    while not CORES and free() < need: time.sleep(5)
    for n in ns: fd = os.open(f'{OUT}/{n}.started', os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(fd, time.strftime('%F %T').encode()); os.close(fd)
    t0 = time.time(); logs = [f'{D}/log/sealpick_{ns[0]}_{i}.txt' for i in range(parts)]; ps = [subprocess.Popen(c, env=e, stdout=open(l, 'w'), stderr=subprocess.STDOUT) for (c, e), l in zip(cmds, logs)]; rc = [p.wait() for p in ps]; ok = not any(rc) and all(len(glob.glob(f'{OUT}/{n}_p*.npz')) == parts for n in ns)
    last = [x for x in open(logs[0]).read().splitlines() if x.strip() and 'arn' not in x and 'hugg' not in x and 'linalg' not in x][-len(ns) - 1:]; say(f'{" ".join(ns)}: ' + ('done' if ok else f'FAILED {rc}') + f', {"processor" if CORES else "GPU"}, {parts} part(s), {time.time() - t0:.0f}s | ' + ' || '.join(last)[:1500])
