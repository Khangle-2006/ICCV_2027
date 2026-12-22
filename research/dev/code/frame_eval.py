"""What does one more look, framed by the answer, buy?   usage: frame_eval.py S SET SEED MARGIN NPARTS [walk]"""
import sys, os; S, st, seed, mg, n = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), int(sys.argv[5]); sys.path[:0] = [S + '/r4/code']; os.environ.setdefault('KK_ROOT', S + '/r3work')
import numpy as np, cv2, looks; cv2.setNumThreads(1); from multiprocessing import Pool
F = [dict(np.load(f'{S}/r5/frm_{st}_m{mg:g}_{p}.npz')) for p in range(n)]; o = np.argsort(np.concatenate([f['ids'] for f in F])); F = {k: np.concatenate([f[k] for f in F])[o] for k in F[0]}; A = dict(np.load(f'{S}/r5/ans_{st}_s{seed}.npz')); imgs, im, cen, masks, grp, g0 = looks.base(S, st)


def one(c):
    j = A['sel'][c]; g = masks(j)[0] > 0; hh, ww = g.shape; y, x, H, W, th, tw = F['win'][c]; sh = F['shell'][c][:th * tw].reshape(th, tw); fl = np.zeros((H, W), np.uint8)
    def back(tok): fl[:] = 0; fl[y:y + th * 14, x:x + tw * 14] = np.kron(tok.astype(np.uint8), np.ones((14, 14), np.uint8)); return cv2.resize(fl, (ww, hh), interpolation=cv2.INTER_NEAREST) > 0
    iou = lambda M: (M & g).sum() / max((M | g).sum(), 1); cov = []
    gs = cv2.resize(g.astype(np.float32), (W, H), interpolation=cv2.INTER_AREA if H < hh else cv2.INTER_LINEAR); cv = gs[y:y + th * 14, x:x + tw * 14].reshape(th, 14, tw, 14).mean((1, 3)); tot = gs.sum() / 196; I = np.bincount(np.minimum(sh.reshape(-1), 56), weights=cv.reshape(-1), minlength=57)[:56].cumsum(); N = np.bincount(np.minimum(sh.reshape(-1), 56), minlength=57)[:56].cumsum(); cur = I / (N + tot - I)
    q = F['q'][c] - 100 * (F['cut'][c] > 0); qs = 1 / (1 + np.exp(-q)); old = A['iou'][c][0]; l, k = A['pick'][c]; vold = A['val'][c][l, k]; y0, x0, H0, W0, th0, tw0 = A['win'][c][l]
    # agreement of every new region with the old answer, to keep the meaning of the answer while the grid gets finer
    f0 = np.zeros((H0, W0), np.uint8); f0[y0:y0 + th0 * 14, x0:x0 + tw0 * 14] = np.kron((A['shell'][c][l][:th0 * tw0] <= k).reshape(th0, tw0).astype(np.uint8), np.ones((14, 14), np.uint8)); m0 = cv2.resize(f0, (ww, hh), interpolation=cv2.INTER_NEAREST).astype(np.float32); ms = cv2.resize(m0, (W, H), interpolation=cv2.INTER_AREA if H < hh else cv2.INTER_LINEAR); c0 = ms[y:y + th * 14, x:x + tw * 14].reshape(th, 14, tw, 14).mean((1, 3)); t0 = ms.sum() / 196; I0 = np.bincount(np.minimum(sh.reshape(-1), 56), weights=c0.reshape(-1), minlength=57)[:56].cumsum(); ag = I0 / (N + t0 - I0)
    b = [int(q.argmax()), int(ag.argmax()), int((qs * ag).argmax()), int((np.sqrt(qs) * ag).argmax())]; pot = F['pot'][c][:th * tw].reshape(th, tw); return [old] + [cur[i] for i in b] + [iou(back(pot > .5)), iou(back(pot > .3)), cur.max(), max(cur.max(), old), F['zoom'][c], qs.max(), vold]


if __name__ == '__main__':
    with Pool(16) as p: r = np.array(p.map(one, range(len(A['sel'])), chunksize=8))
    names = ['old answer', 'new look: own pick', 'new look: closest to the old answer', 'own value x agreement', 'sqrt(value) x agreement', 'anchored .5', 'anchored .3', 'best region of the new look', 'best of new look and old answer', 'zoom', 'value new', 'value old']; print(st, len(r)); [print(f'   {a:38s} {b:.4f}') for a, b in zip(names, r.mean(0))]; np.savez(f'{S}/r5/frmeval_{st}_m{mg:g}.npz', r=r, names=np.array(names))
