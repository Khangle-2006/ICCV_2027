"""Would one number that favours larger (or smaller) regions help?  argmax of value + lam * log(size) over all looks and stops, for a range of lam, on three dev sets.
usage: tilt.py S seed"""
import sys, os; S, sd = sys.argv[1:3]; sys.argv = [sys.argv[0], S, f'{S}/r5/ans_spelke_dev_s{sd}.npz', 'spelke_dev', '10']; sys.path.insert(0, S + '/r5/code'); import numpy as np, cv2, importlib, multi
from concurrent.futures import ProcessPoolExecutor
LAM = np.array([-.2, -.1, -.05, -.02, 0, .02, .05, .1, .15, .2, .3])


def one(i):
    A = multi.regions(i); n = A.sum(1); v = multi.z['val'][i].reshape(-1).copy(); ok = (v > -50) & (n > 0); T = np.stack([cv2.resize((np.asarray(m) > 0).astype(np.float32), (multi.C, multi.C), interpolation=cv2.INTER_AREA).reshape(-1) for m in multi.masks(int(multi.sel[i]))]); tn = T.sum(1); it = A @ T.T; G = it / np.maximum(n[:, None] + tn[None] - it, 1e-6); p = np.where(ok, v if (v[ok].min() >= 0 and v[ok].max() <= 1) else 1 / (1 + np.exp(-v)), -9); return np.stack([G[int(np.argmax(p + l * np.log(np.maximum(n, 1) / 4096.)))] for l in LAM])


if __name__ == '__main__':
    for st in ('spelke_dev', 'coco_dev', 'davis_train'):
        sys.argv = [sys.argv[0], S, f'{S}/r5/ans_{st}_s{sd}.npz', st, '10']; importlib.reload(multi); N = len(multi.sel)
        with ProcessPoolExecutor(8) as ex: R = np.stack(list(ex.map(one, range(N), chunksize=16)))
        print(st, sd, N, ' '.join(f'{l:g}:{100 * x:.1f}' for l, x in zip(LAM, R.mean(0)[:, 0])), '| group ' + ' '.join(f'{100 * x:.1f}' for x in R.mean(0)[:, 1]) if R.shape[2] > 1 else '', flush=True)
