"""every sealed set, loaded exactly as the scorers load it (frozen code): same number of pictures, clicks and masks; every click lies in its own mask; mask and picture have the same shape.  No model."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import HERE, ROOT, BIG
import sys, os, time; S, w = sys.argv[1:3]; sys.path.insert(0, BIG + '/sealed_code'); sys.path.insert(1, HERE); os.environ.setdefault('KK_ROOT', S + '/r3work'); os.environ['CUDA_VISIBLE_DEVICES'] = ''; import numpy as np; t = time.time()
if w == 'fbms': import fbms; I, M, K, C = fbms.load('Testset', 3, []); im = K[:, 0]; cen = None
elif w == 'motion': import motset; I, im, M, cen, K = motset.load(S, 'test')
elif w == 'cocopan': import cocopan; I, im, M, cen, K = cocopan.load(S, 400, use_dev=False)
elif w in ('pin', 'pinpub'): import pin; I, im, M, cen, K = pin.load('val', 400, public=w == 'pinpub')
elif w == 'spelke': import official; D = official.load(S, 'all'); I = [d[1] for d in D]; im = np.concatenate([[k] * len(d[2]) for k, d in enumerate(D)]); M = [m for d in D for m in d[2]]; cen = [((c[0] + .5) / 256, (c[1] + .5) / 256) for d in D for c in d[3]]
else: import sets5; I, M, N = sets5.load(w, 500 if w == 'sbd' else 10 ** 9); im = np.arange(len(I)); cen = None
n = len(M); ok = len(im) == n and (cen is None or len(cen) == n); sh = sum(M[j].shape != I[im[j]].shape[:2] for j in range(n)); ins = None
if cen is not None: ins = sum(bool(M[j][min(M[j].shape[0] - 1, int(cen[j][1] * M[j].shape[0])), min(M[j].shape[1] - 1, int(cen[j][0] * M[j].shape[1]))] > 0) for j in range(n))
print(f'{w:10s} pictures {len(I)} objects {n} counts agree {ok} | other shape {sh} | clicks inside their own mask {ins if ins is not None else "computed from the mask"} | empty masks {sum(not (np.asarray(m) > 0).any() for m in M)} | {time.time() - t:.0f}s', flush=True)
