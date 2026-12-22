"""first answer only (tokens and pixels) for the objects of a development set: detail1.py S READER STAGE2 SET      env CAP, MAX, TAG, RES"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import HERE, ROOT, BIG
import sys, os, time; S, rd, s2, st = sys.argv[1:5]; sys.path.insert(0, HERE); os.environ.setdefault('KK_ROOT', S + '/r3work'); import numpy as np, torch, engine9 as e9, sets5, looks; torch.cuda.set_per_process_memory_fraction(.3); t0 = time.time()
imgs, im, cen, masks, grp, g0 = looks.base(S, st); sel = np.sort(np.random.default_rng(3).permutation(len(im))[:int(os.environ.get('MAX', 10 ** 9))]); M = [(np.asarray(masks(j)[0]) > 0).astype(np.int8) for j in sel]; im, cen = np.asarray(im)[sel], np.asarray(cen)[sel]; m = e9.Model(S, rd, s2); R = np.zeros((len(M), 2)); g = {}
for j in range(len(M)): g.setdefault((imgs[im[j]].shape[:2], M[j].shape), []).append(j)
for (sh, ms), q in g.items():
    for a in range(0, len(q), 12):
        js = q[a:a + 12]; s = m.start(imgs, im[js], [[(float(cen[j][0]), float(cen[j][1]), 1)] for j in js])
        for i, token in enumerate((True, False)): A, o = m.answer(s, ms, token=token); R[js, i] = [sets5.iou(x, M[j]) for x, j in zip(A.cpu().numpy(), js)]
np.savez(f'{os.environ["RES"]}/{st}_{os.environ["TAG"]}.npz', R=R, im=im); print(f'{st:12s} CAP {os.environ.get("CAP")} N {len(R)} tokens {100 * R[:, 0].mean():.2f} pixels {100 * R[:, 1].mean():.2f} | {time.time() - t0:.0f}s', flush=True)
