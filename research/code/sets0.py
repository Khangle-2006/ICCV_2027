"""Rules for several answers, pixels: the overlap rule, the region that adds most under the belief of the trusted look ('look'), the same under the average belief of the looks taken ('gain').
usage: sets0.py S READER STAGE2 SET [max objects]     env PART=i/n, RES (folder for the per-object file), TAG;   sets0.py S show SET TAG  (puts the parts together)"""
import sys, os, time, glob; S, rd = sys.argv[1:3]; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); os.environ.setdefault('KK_ROOT', S + '/r3work'); import numpy as np; MS = (1, 2, 3, 4, 6); RULES = ('overlap', 'look', 'gain'); OUT = os.environ.get('RES', S + '/r5')


def table(name, R, im):
    """means, and 95 % intervals of differences at three answers, resampling pictures"""
    u, i = np.unique(im, return_inverse=True); c = np.bincount(i).astype(float); j = np.random.default_rng(0).integers(0, len(u), (4000, len(u)))
    ci = lambda a, b, k: [round(100 * float(x), 1) for x in np.quantile((lambda s: s[j].sum(1) / c[j].sum(1))(np.bincount(i, R[a][:, k] - R[b][:, k])), [.025, .975])]
    print(name, len(im), 'objects | best of', MS, ' | '.join(f'{k} {(100 * R[k].mean(0)).round(1).tolist()}' for k in RULES), '| at 3: gain-overlap', ci('gain', 'overlap', 2), 'gain-look', ci('gain', 'look', 2), flush=True)


if rd == 'show':
    st, tag = sys.argv[3:5]; z = [np.load(f) for f in sorted(glob.glob(f'{OUT}/sets_{st}_{tag}_p*.npz'))]; table(f'{st} {tag} ({len(z)} parts)', {k: np.concatenate([q[k] for q in z]) for k in RULES}, np.concatenate([q['im'] for q in z])); sys.exit()
import torch, engine9 as e9, sets5, looks; s2, st = sys.argv[3:5]; mx = int(sys.argv[5]) if len(sys.argv) > 5 else 10 ** 9; torch.cuda.set_per_process_memory_fraction(float(os.environ.get('FRAC', '.3'))); t0 = time.time(); i_, n_ = map(int, os.environ.get('PART', '0/1').split('/')); BS = int(os.environ.get('BS', 12))
imgs, im, cen, masks, grp, g0 = looks.base(S, st); sel = np.sort(np.random.default_rng(3).permutation(len(im))[:mx])[i_::n_]; M = [(np.asarray(masks(j)[0]) > 0).astype(np.int8) for j in sel]; im = np.asarray(im)[sel]; m = e9.Model(S, rd, s2); R = {w: np.zeros((len(M), len(MS))) for w in RULES}; g = {}
for j in range(len(M)): g.setdefault((imgs[im[j]].shape[:2], M[j].shape), []).append(j)
for (sh, ms), q in g.items():
    for a in range(0, len(q), BS):
        js = q[a:a + BS]; s = m.start(imgs, im[js], [[(float(cen[sel[j]][0]), float(cen[sel[j]][1]), 1)] for j in js])
        for h in RULES: u = np.array([[sets5.iou(x[i], M[j]) for i, j in enumerate(js)] for x in m.several(s, ms, m=max(MS), how=h)[0].cpu().numpy()]); R[h][js] = np.stack([u[:k].max(0) for k in MS], 1)
np.savez(f'{OUT}/sets_{st}_{os.environ.get("TAG", rd + "+" + s2)}_p{i_}.npz', **R, im=im, idx=sel); table(f'{st} part {i_}/{n_} {time.time() - t0:.0f}s', R, im)
