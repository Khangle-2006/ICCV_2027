"""seconds per object of the research engine on the GPU, by part: speed_gpu.py S READER STAGE2 SET n BS"""
import sys, os, time; S, rd, s2, st, n, B = sys.argv[1:7]; n, B = int(n), int(B); sys.path.insert(0, S + '/r5/code'); os.environ.setdefault('KK_ROOT', S + '/r3work'); import numpy as np, torch, engine9 as e9, looks; torch.cuda.set_per_process_memory_fraction(.3); I, im, cen, masks, grp, g0 = looks.base(S, st); im = np.asarray(im); m = e9.Model(S, rd, s2); g = {}
for j in range(len(im)): g.setdefault(I[im[j]].shape[:2], []).append(j)
js = max(g.values(), key=len)[:n]; T = {}
def t(k, f): torch.cuda.synchronize(); a = time.time(); r = f(); torch.cuda.synchronize(); T[k] = T.get(k, 0) + time.time() - a; return r
for rep in range(2):
    T.clear()
    for a in range(0, len(js), B): b = js[a:a + B]; sh = I[im[b[0]]].shape[:2]; s = t('start', lambda: m.start(I, im[b], [[(float(cen[j][0]), float(cen[j][1]), 1)] for j in b])); r = t('read', lambda: m.read(s)); X, o = t('answer', lambda: m.answer(s, sh)); Y = t('three answers', lambda: m.several(s, sh, m=3)); f = m.fork(s); q = t('ask', lambda: m.ask(f, o['rd'], o['v0'], o['ks'])); t('click', lambda: m.click(s, [(.5, .5, 0)] * len(b))); t('answer after click', lambda: m.answer(s, sh))
print(st, len(js), 'objects, batch', B, {k: round(v / len(js), 4) for k, v in T.items()}, 'seconds per object')
