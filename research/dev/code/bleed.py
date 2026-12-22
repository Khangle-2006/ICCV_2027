"""How far may the pixel step leave the tokens of the region?  first answer of every development object: as it is, limited to 1 or 2 tokens around the region (always, or only for small regions), tokens only; by size of the answer.
usage: bleed.py S READER STAGE2 SET [max objects]"""
import sys, os, time; S, rd, s2, st = sys.argv[1:5]; mx = int(sys.argv[5]) if len(sys.argv) > 5 else 10 ** 9; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); os.environ.setdefault('KK_ROOT', S + '/r3work')
import numpy as np, torch, torch.nn.functional as F, engine9 as e9, sets5, looks; torch.cuda.set_per_process_memory_fraction(.3); t0 = time.time(); dev = 'cuda'
imgs, im, cen, masks, grp, g0 = looks.base(S, st); sel = np.sort(np.random.default_rng(3).permutation(len(im))[:mx]); M = [(np.asarray(masks(j)[0]) > 0).astype(np.int8) for j in sel]; im = np.asarray(im)[sel]; m = e9.Model(S, rd, s2); g = {}
for j in range(len(M)): g.setdefault((imgs[im[j]].shape[:2], M[j].shape), []).append(j)
real = F.interpolate; LIM = [None]
def patched(x, size=None, **kw):
    u = real(x, size, **kw)
    if LIM[0] is None or kw.get('mode') != 'bicubic': return u
    reach, G = LIM[0]; ok = real(F.max_pool2d(G.float()[:, None], 2 * reach + 1, 1, reach), size, mode='nearest') > 0; return torch.where(ok, u, x.amin((2, 3), keepdim=True))
F.interpolate = patched; R = np.zeros((len(M), 4)); Z = np.zeros((len(M), 2))
for (sh, ms), q in g.items():
    for a in range(0, len(q), 12):
        js = q[a:a + 12]; s = m.start(imgs, im[js], [[(float(cen[sel[j]][0]), float(cen[sel[j]][1]), 1)] for j in js]); LIM[0] = None; X, o = m.answer(s, ms); l, k, r = o['look'], o['stop'], o['rd']; tok, W = m.pixels(s, r, l, k, token=True); G = tok[:, ::m.ps, ::m.ps] > .5; out = [m.to_frame(tok, W, *ms), X]
        for reach in (1, 2): LIM[0] = (reach, G); pot, W = m.pixels(s, r, l, k); out.append(m.to_frame(pot, W, *ms))
        LIM[0] = None; n = G.sum((1, 2)).cpu().numpy(); out = [x.cpu().numpy() for x in out]
        for i, j in enumerate(js): R[j] = [sets5.iou(x[i], M[j]) for x in out]; Z[j] = n[i], (M[j] > 0).mean()
np.savez(f'{S}/r5/exp/bleed_{st}.npz', R=R, Z=Z, im=im); R = 100 * R; n = Z[:, 0]; print(f'{st} {len(R)} objects {time.time() - t0:.0f}s | tokens, as it is, within 1, within 2 tokens')
for nm, w in (('all', n > 0), ('1-5', n < 6), ('6-23', (n >= 6) & (n < 24)), ('24-63', (n >= 24) & (n < 64)), ('64-', n >= 64), ('thing < .2 %', Z[:, 1] < .002), ('thing .2-1 %', (Z[:, 1] >= .002) & (Z[:, 1] < .01))):
    if w.sum() > 4: d = R[w, 2:] - R[w, 1:2]; print(f'   {nm:13s} {w.sum():5d}', R[w].mean(0).round(1), 'difference', d.mean(0).round(2), '+-', (d.std(0) / w.sum() ** .5).round(2))
