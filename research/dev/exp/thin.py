"""thin.py S KEEP : my own samask run on coco_dev starts 15 processes; keep the first KEEP, stop the others at once and run their parts one by one (4 at a time) when the first ones are done."""
import os, sys, time, signal, subprocess; S, keep = sys.argv[1], int(sys.argv[2]); script = S + '/r5/code/samask.py'
def mine():
    o = {}
    for p in filter(str.isdigit, os.listdir('/proc')):
        try:
            if os.stat('/proc/' + p).st_uid != os.getuid(): continue
            a = open(f'/proc/{p}/cmdline', 'rb').read().decode(errors='ignore').split('\0')
            if script in a and 'coco_dev' in a and 'python' in a[0]: o[int(p)] = int(a[a.index('coco_dev') + 1])
        except (FileNotFoundError, ProcessLookupError, PermissionError, ValueError): pass
    return o
t = time.time()
while len(mine()) < 15 and time.time() - t < 3600: time.sleep(1)
m = mine(); late = sorted(v for v in m.values() if v >= keep); [os.kill(p, signal.SIGTERM) for p, v in m.items() if v >= keep]; print('stopped parts', late, flush=True)
while any(v < keep for v in mine().values()): time.sleep(3)
core = [44, 45, 46, 47, 48, 49]; run = []
for i, v in enumerate(late):
    while sum(p.poll() is None for p in run) >= 6: time.sleep(2)
    run.append(subprocess.Popen(['taskset', '-c', str(core[i % 6]), 'env', 'OPENBLAS_NUM_THREADS=1', 'OMP_NUM_THREADS=1', 'MAX=400', f'RES={S}/r5/exp/sam', S + '/gvenv/bin/python', '-I', '-B', S + '/r5/code/oncpu.py', '1', script, S, 'coco_dev', str(v), '15'], stdout=open(f'{S}/r5/exp/sam/log_coco_dev_{v}.txt', 'w'), stderr=subprocess.DEVNULL))
[p.wait() for p in run]; print('late parts done', time.strftime('%H:%M:%S'))
