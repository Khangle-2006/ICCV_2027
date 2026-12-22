"""Scores one locked model once on the sealed sets, always with the same frozen copy of the code.
usage: seal.py S KIND MODEL TAG WHERE SET...        (env CAP=256; DRY=1 only prints the commands; REH=n rehearses with n objects of practice sets and the current code)
KIND   ours (MODEL = READER+STAGE2) | rule (MODEL = READER@c1,c2,..: no learned part) | dec (MODEL = checkpoint of the mask decoder; one click only) | sam (MODEL = sam_vit_b_01ec64, the official weights; env SAM_FIRST; the embeddings are made before by sam_feat.py)
       | samlig (SAM's masks, chosen by MODEL = belief:READER+STAGE2 | growth:READER@THRESHOLD | dec:CHECKPOINT | largest | middle | smallest; sam_lig.py)
WHERE  gpu:CPUS | cpu:FIRST:N (N processes with one thread each)
SET    spelke fbms motion cocopan pin pinpub grabcut berkeley davis345 sbd, and for ours ask_spelke ask_motion ask_davis345"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import HERE, ROOT, BIG
import sys, os, subprocess, hashlib, shutil, glob, time, stat; S, kind, model, tag, where = sys.argv[1:6]; sets = sys.argv[6:]; D = BIG; K, RES, LOG = D + '/sealed_code' + {'sam': '_sam', 'samlig': '_samlig'}.get(kind, ''), D + '/sealed', f'{D}/log/seal_{tag}.txt'; DRY, REH = bool(os.environ.get('DRY')), os.environ.get('REH'); SRC = K
if REH: SRC, RES = HERE, S + '/r5/cpu/reh_' + time.strftime('%H%M%S'); LOG = f'{RES}/log_{tag}.txt'
assert os.environ.get('CAP') == '256' and kind in ('ours', 'rule', 'dec', 'sam', 'samlig'); sha = lambda f: hashlib.sha256(open(f, 'rb').read()).hexdigest()[:12] if os.path.exists(f) else 'none'; say = lambda t: (print(t, flush=True), DRY or open(LOG, 'a').write(t + '\n')); os.makedirs(RES, exist_ok=True)
if SRC == K and not os.path.isdir(K) and not DRY:                                                         # the first call freezes the code: read-only, with check sums
    shutil.copytree(HERE, K + '.tmp', ignore=shutil.ignore_patterns('__pycache__')); f = sorted(glob.glob(K + '.tmp/*')); open(K + '.tmp/SHA256', 'w').write(''.join(f'{hashlib.sha256(open(q, "rb").read()).hexdigest()}  {q.replace(K + ".tmp", K)}\n' for q in f if os.path.isfile(q))); [os.chmod(q, stat.S_IRUSR | stat.S_IRGRP) for q in glob.glob(K + '.tmp/*')]; os.rename(K + '.tmp', K); os.chmod(K, stat.S_IRUSR | stat.S_IXUSR | stat.S_IRGRP | stat.S_IXGRP)
ONE = dict(fbms=('fbms_test', {}), motion=('motion_test', {}), cocopan=('cocopan', dict(M='6', MAX='400')), pin=('pin_val', dict(M='10', MAX='400')), pinpub=('pinpub_val', dict(M='10', MAX='400'))); CLICK = dict(grabcut=10 ** 9, berkeley=10 ** 9, davis345=10 ** 9, sbd=500); ASK = dict(ask_spelke=('spelke', 120), ask_motion=('motion_test', 500), ask_davis345=('davis345', 345)); ASK.update({k.replace('ask_', 'mid_'): v for k, v in ASK.items()})               # mid_...: one more control, halving with the middle ring (TAG must be another one)

if REH: ONE = {k: ({'fbms_test': 'fbms_train', 'motion_test': 'motion_dev', 'cocopan': 'cocopan_dev', 'pin_val': 'pin_train', 'pinpub_val': 'pinpub_train'}[n], {**e, 'MAX': REH}) for k, (n, e) in ONE.items()}; CLICK = dict(spelke_dev=int(REH), coco_dev=int(REH), davis_train=int(REH)); ASK = dict(ask_spelke=('spelke_dev', int(REH)), ask_motion=('motion_dev', int(REH)), ask_davis345=('davis_train', int(REH))); ASK.update({k.replace('ask_', 'mid_'): v for k, v in ASK.items()})


def job(s):
    """-> result file (without _p0.npz), script, arguments, environment, whether the part goes into PART (else the last two arguments)"""
    r, g = model.split('+') if kind == 'ours' else (model.split('@') + [''])[:2]
    if kind == 'samlig':                                                                                  # the same scripts as for sam; which mask is the answer is decided by PICK
        w = 'dev' if REH else 'all'; pk, _, md = model.partition(':'); rd, _, s2 = md.partition('+'); e = dict(PICK=pk, **({'READER': rd} if rd else {}), **({'STAGE2': s2} if s2 else {}))
        if s == 'spelke': return 'off_' + w, 'sam_lig.py', ['spelke_off'], dict(e, WHICH=w, **(dict(MAX=REH) if REH else {})), False
        if s in ONE: return 'one_' + ONE[s][0], 'sam_lig.py', [ONE[s][0]], dict(e, **ONE[s][1]), False
        return 'noc_' + s, 'sam_lig.py', ['click:' + s], dict(e, MAX=str(CLICK[s]), NC='20'), False
    if kind == 'sam':
        w = 'dev' if REH else 'all'
        if s == 'spelke': return 'off_' + w, 'sam_one.py', ['spelke_off'], dict(WHICH=w, **(dict(MAX=REH) if REH else {})), False
        if s in ONE: return 'one_' + ONE[s][0], 'sam_one.py', [ONE[s][0]], ONE[s][1], False
        return 'noc_' + s, 'sam_one.py', ['click:' + s], dict(MAX=str(CLICK[s]), NC='20'), False
    if s == 'spelke': w = 'dev' if REH else 'all'; return 'off_' + w, *{'ours': ('official.py', [r, g, w]), 'rule': ('rule_one.py', [r, 'spelke_off', g]), 'dec': ('dec_one.py', [r, 'spelke_off'])}[kind], dict(WHICH=w, **(dict(MAX=REH) if REH else {})), False
    if s in ONE: n, e = ONE[s]; return 'one_' + n, *{'ours': ('score9.py', [r, g, n]), 'rule': ('rule_one.py', [r, n, g]), 'dec': ('dec_one.py', [r, n])}[kind], e, False
    if s in CLICK:
        if kind == 'dec': return 'one_' + s, 'dec_one.py', [r, s], dict(MAX=str(CLICK[s]), M='3'), False     # the decoder takes one click
        return 'noc_' + s, *(('noc.py', [r, g, s, '20', str(CLICK[s])]) if kind == 'ours' else ('rule_one.py', [r, 'click:' + s, g])), dict(MAX=str(CLICK[s]), NC='20'), False
    assert kind == 'ours' and s.startswith('mid_') == tag.endswith('mid'), 'questions need the belief; mid_... needs a tag that ends in mid'; n, m = ASK[s]; return 'ask_' + n, 'ask9.py', [r, g, n, '3', str(m)], dict(WAYS='mid' if s.startswith('mid_') else 'cut,half,random,user,set'), True


files = {'ours': lambda: model.split('+'), 'rule': lambda: [model.split('@')[0]], 'dec': lambda: [model], 'sam': lambda: [], 'samlig': lambda: model.partition(':')[2].split('@')[0].split('+') if ':' in model else []}[kind]()
def room():
    """waits until the graphics card has the memory that this run may take (FRAC of 16 GB and the context); a run that fails for want of memory would leave a mark without a result"""
    need = float(os.environ.get('FRAC', '.4')) * 16280 + 350
    while int(subprocess.run('nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 1'.split(), capture_output=True, text=True).stdout.split()[0]) < need: time.sleep(5)


for s in sets:
    out, script, args, env, by_env = job(s); mark = f'{RES}/{out}_{tag}.started'
    if where.startswith('gpu:') and not DRY and not os.path.exists(mark): room()
    if not DRY:
        try: os.close(os.open(mark, os.O_CREAT | os.O_EXCL))                                              # two calls can never score the same set with the same tag
        except FileExistsError: say(f'{out} {tag}: already scored or being scored'); continue
    say(f'{time.strftime("%F %T")} {out} {kind} {model} ' + ' '.join(f'{f}:{sha(f"{D}/out/{f}.pt")}' for f in files) + (f'weights:{sha(D + "/weights/" + model + ".pth")} first={os.environ["SAM_FIRST"]}' if kind == 'sam' else f' sam_vit_b:{sha(D + "/weights/sam_vit_b_01ec64.pth")}' if kind == 'samlig' else '') + f' CAP=256 code={sha(SRC + "/SHA256")} {where}'); env = {**os.environ, 'CAPG': '0', **env, **({} if REH else {'SEALED': 'open'}), 'RES': RES, 'TAG': tag}; t0 = time.time()
    if where.startswith('gpu:'): runs = [([S + '/r4/gpy', where[4:], f'{SRC}/{script}', S, *args] + ([] if by_env else ['0', '1']), {**env, 'FRAC': os.environ.get('FRAC', '.4')})]
    else:
        a, n = (int(v) for v in where[4:].split(':')); runs = [(['taskset', '-c', str(a + i), S + '/gvenv/bin/python', '-I', '-B', SRC + '/oncpu.py', '1', f'{SRC}/{script}', S, *args] + ([] if by_env else [str(i), str(n)]), {**env, 'BS': '2', 'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1', **({'PART': f'{i}/{n}'} if by_env else {})}) for i in range(n)]
    if DRY: print('   ', ' '.join(runs[-1][0]), {k: v for k, v in runs[-1][1].items() if k not in os.environ or os.environ[k] != v}); continue
    P = [subprocess.Popen(c, env=e, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) for c, e in runs]; O = []
    import threading; T = [threading.Thread(target=lambda p=p: O.append(p.communicate()[0])) for p in P]; [t.start() for t in T]; [t.join() for t in T]; bad = [p.returncode for p in P if p.returncode]
    for o in O if bad or len(P) == 1 else O[:1]: say('\n'.join(l for l in o.split('\n')[-40 if bad else -8:] if l.strip() and not any(w in l.lower() for w in ('warn', 'hugg')))[:4000])
    say(f'{time.strftime("%F %T")} {out} {tag}: ' + (f'FAILED {bad}' if bad else f'done, {len(glob.glob(f"{RES}/{out}_{tag}_p*.npz"))} of {len(P)} parts, {time.time() - t0:.0f}s'))
