"""SpelkeBench with the official measures (the repository's evaluate_folder.py): predictions of one image are matched with its segments.
AR: one-to-one matching, recall averaged over np.arange(.5,.95,.05), then over images. mIoU A: for every segment the best IoU over ALL predictions of the
image (the code of the benchmark); mIoU B: the matched pairs; strict: every poke against its own segment (the stricter number we use elsewhere).
usage: official.py S READER STAGE2 [dev|test|all] [part nparts]     env TOKEN=1 (no pixel growth), TAG, MAX (images), FRAC"""
import sys, os, time, json; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np; from scipy.optimize import linear_sum_assignment
TH = np.arange(.50, .95, .05)


def scores(M, G):
    """M: n x h x w bool predictions (n-th poke), G: n x h x w bool segments -> AR, mIoU A, mIoU B, strict mIoU, strict recall"""
    m, g = M.reshape(len(M), -1).astype(np.float32), G.reshape(len(G), -1).astype(np.float32); i = m @ g.T; u = m.sum(1)[:, None] + g.sum(1)[None] - i; I = i / np.maximum(u, 1); r, c = linear_sum_assignment(-I); h = np.zeros(len(G)); h[c] = I[r, c]; d = np.diagonal(I); return np.array([(h[None] >= TH[:, None]).mean(), I.max(0).mean(), h.mean(), d.mean(), (d[None] >= TH[:, None]).mean()]), d


def binary(s):
    """the file mixes masks of 0/1, 0/255 and soft masks of 0..1, also within one image: cut every mask at half of its own maximum"""
    return s > .5 * s.reshape(len(s), -1).max(1)[:, None, None]


def load(S, which='dev', mx=10 ** 9):
    """official images with ALL their segments and centroids; the split is the one of round 3 (147 dev images, 400 test images)"""
    import h5py; sys.path.insert(0, S + '/r3work/code'); f = h5py.File(S + '/data/spelke_bench.h5', 'r'); keys = sorted(f.keys()); z = np.load(S + '/r5/spelke_split.npz'); sel = {'dev': z['dev'], 'test': ~z['dev'], 'all': z['dev'] | True}[which]; out = []
    for i in np.flatnonzero(sel)[:mx]: g = f[keys[i]]; s, c = np.asarray(g['segment'][:]), np.asarray(g['centroid'][:], float); assert len(c) >= len(s), keys[i]; out.append((keys[i], g['rgb'][:], binary(s), c[:len(s)]))      # one test image (entityseg_1_image1406) has a ninth point for its eighth segment; point k belongs to segment k
    return out


if __name__ == '__main__':
    S, rd, s2 = sys.argv[1:4]; which = sys.argv[4] if len(sys.argv) > 4 else 'dev'; part, np_ = (int(sys.argv[5]), int(sys.argv[6])) if len(sys.argv) > 6 else (0, 1); assert which == 'dev' or os.environ.get('SEALED') == 'open', 'test images are scored once, after the settings are locked'
    import torch, engine9 as e9; torch.cuda.set_per_process_memory_fraction(float(os.environ.get('FRAC', '.3'))); t0 = time.time(); D = load(S, which, int(os.environ.get('MAX', 10 ** 9)))[part::np_]; tok = bool(int(os.environ.get('TOKEN', 0))); m = e9.Model(S, rd, None if s2 == 'none' else s2)
    imgs = [d[1] for d in D]; im = np.concatenate([[k] * len(d[2]) for k, d in enumerate(D)]); assert all(np.isfinite(d[3]).all() and d[2].any((1, 2)).all() for d in D); cen = np.concatenate([np.clip(np.round(d[3]), 0, 255) for d in D]); P = np.zeros((len(im), 256, 256), bool); V = np.zeros(len(im)); B = int(os.environ.get('BS', 12))
    for a in range(0, len(im), B): js = np.arange(a, min(a + B, len(im))); st = m.start(imgs, im[js], [[((cen[j, 0] + .5) / 256, (cen[j, 1] + .5) / 256, 1)] for j in js]); M, o = m.answer(st, (256, 256), token=tok); P[js] = M.cpu().numpy(); V[js] = o['value'].cpu().numpy()
    R = [scores(P[im == k], d[2]) for k, d in enumerate(D)]; A = np.stack([r[0] for r in R]); tag = os.environ.get('TAG', f'{rd}+{s2}' + ('+token' if tok else '')); np.savez(f'{os.environ.get("RES", S + "/r5")}/off_{which}_{tag}_p{part}.npz', A=A, key=[d[0] for d in D], strict=np.concatenate([r[1] for r in R]), im=im, value=V, bits=np.packbits(P, axis=-1)); b = A[np.random.default_rng(0).integers(0, len(A), (2000, len(A)))].mean(1); lo, hi = np.percentile(b, [2.5, 97.5], axis=0)
    print(f'{tag} {which}: {len(D)} images {len(im)} segments {time.time() - t0:.0f}s | ' + ' | '.join(f'{n} {v:.4f} [{l:.3f}, {h:.3f}]' for n, v, l, h in zip(('AR', 'mIoU A', 'mIoU B', 'strict mIoU', 'strict AR'), A.mean(0), lo, hi)), flush=True)
