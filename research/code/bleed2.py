"""Rules for how far the pixel step may leave a region of n tokens, first answer and the best of three, every development object (or a sample).   usage: bleed2.py S READER STAGE2 SET [max objects]
as: no limit | n24: one token if n < 24 | q4, q3, q2: at most max(1, round(sqrt(n)/4, /3, /2)) tokens"""
import sys, os, time; S, rd, s2, st = sys.argv[1:5]; mx = int(sys.argv[5]) if len(sys.argv) > 5 else 10 ** 9; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); os.environ.setdefault('KK_ROOT', S + '/r3work')
import numpy as np, torch, torch.nn.functional as F, engine9 as e9, sets5, looks; torch.cuda.set_per_process_memory_fraction(.3); t0 = time.time(); dev = 'cuda'
imgs, im, cen, masks, grp, g0 = looks.base(S, st); sel = np.sort(np.random.default_rng(3).permutation(len(im))[:mx]); M = [(np.asarray(masks(j)[0]) > 0).astype(np.int8) for j in sel]; im = np.asarray(im)[sel]; m = e9.Model(S, rd, s2); g = {}
for j in range(len(M)): g.setdefault((imgs[im[j]].shape[:2], M[j].shape), []).append(j)
real = F.interpolate; LIM = [None]; RULES = {'as': lambda n: 99, 'n24': lambda n: 1 if n < 24 else 99, 'q4': lambda n: max(1, round(n ** .5 / 4)), 'q3': lambda n: max(1, round(n ** .5 / 3)), 'q2': lambda n: max(1, round(n ** .5 / 2))}
def patched(x, size=None, **kw):
    u = real(x, size, **kw)
    if LIM[0] is None or kw.get('mode') != 'bicubic': return u
    ok = torch.stack([F.max_pool2d(G_[None, None], 2 * r + 1, 1, r)[0] if r < 32 else torch.ones_like(G_)[None] for G_, r in zip(*LIM[0])]); return torch.where(real(ok, size, mode='nearest') > 0, u, x.amin((2, 3), keepdim=True))
F.interpolate = patched; R = np.zeros((len(M), len(RULES), 3)); Z = np.zeros((len(M), 2)); T3 = []
for (sh, ms), q in g.items():
    for a in range(0, len(q), 12):
        js = q[a:a + 12]; s = m.start(imgs, im[js], [[(float(cen[sel[j]][0]), float(cen[sel[j]][1]), 1)] for j in js]); seen = []
        real_pixels = e9.Model.pixels
        def spy(self, st_, rd_, l, k, token=False, cfg=e9.PIX): seen.append((l, k)); return real_pixels(self, st_, rd_, l, k, True, cfg)
        m.pixels = spy.__get__(m); m.several(s, ms, m=3); del m.pixels; r = m.read(s)
        for t, (l, k) in enumerate(seen[:3]):
            tok, W = m.pixels(s, r, l, k, token=True); G = (tok[:, ::m.ps, ::m.ps] > .5).float(); n = G.sum((1, 2)).cpu().numpy()
            if t == 0: Z[js, 0] = n
            for i, (nm, f) in enumerate(RULES.items()):
                reach = [int(f(v)) for v in n]
                if nm == 'n24' and (n >= 24).all(): R[js, i, t] = R[js, 0, t]; continue
                LIM[0] = None if nm == 'as' else (G, reach); pot, W = m.pixels(s, r, l, k); LIM[0] = None; R[js, i, t] = [sets5.iou(x, M[j]) for x, j in zip(m.to_frame(pot, W, *ms).cpu().numpy(), js)]
        Z[js, 1] = [(M[j] > 0).mean() for j in js]
np.savez(f'{S}/r5/exp/bleed2_{st}.npz', R=R, Z=Z, im=im); n = Z[:, 0]; first, best = 100 * R[..., 0], 100 * R.max(-1); print(f'{st} {len(R)} objects {time.time() - t0:.0f}s | rules', list(RULES))
for nm, w in (('all', n > 0), ('1-23', n < 24), ('24-63', (n >= 24) & (n < 64)), ('64-199', (n >= 64) & (n < 200)), ('200-', n >= 200)):
    if w.sum() > 4:
        for what, X in (('first', first), ('best of 3', best)): d = X[w, 1:] - X[w, :1]; print(f'   {nm:8s} {what:10s} {w.sum():5d}', X[w].mean(0).round(2), 'difference', d.mean(0).round(2), '+-', (d.std(0) / w.sum() ** .5).round(2))
