"""Dev sets of round 4 for any backbone: the windows, pokes and exact token coverage are those of looks.py; features are computed on the fly."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import HERE, ROOT, BIG
import sys, os, numpy as np, torch; sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import looks; dev = 'cuda'; ZO = (1., 1.5, 2., 3.)


class Dev:
    def __init__(s, S, st, zooms=ZO, mx=None):
        os.environ.setdefault('KK_ROOT', S + '/r3work'); s.st = st; s.imgs = looks.base(S, st)[0]; s.L = []; s.cap, s.capg = float(os.environ.get('CAP', 0)), float(os.environ.get('CAPG', 0)); s.low = {}
        for z in zooms:
            f = np.load(f'{S}/r4/looks/{st}_z{z:g}.npz'); d = {k: f[k] for k in ('where', 'poke', 'cov', 'tot', 'edge', 'sel', 'group', 'img', 'grid', 'off', 'size')}; n = len(d['poke'])
            if mx and mx < n: j = np.sort(np.random.default_rng(0).permutation(n)[:mx]); d.update({k: d[k][j] for k in ('where', 'poke', 'cov', 'tot', 'edge', 'sel', 'group', 'img', 'off')})
            s.L.append(d)
        s.n = len(s.L[0]['poke']); s.group = s.L[0]['group']; s.base = 1024 if s.L[0]['size'][0] == s.L[0]['size'][1] else 576; s.zoom = [float(np.sqrt(np.prod(d['size'] / 14) / s.base)) for d in s.L]; s.tot = s.L[0]['tot'] / s.zoom[0] ** 2

    def image(s, i, l):
        """image i as look l may see it: longer side at most CAP * zoom ** CAPG pixels (0: all of it)"""
        from engine9 import plain; return plain(np.asarray(s.imgs[i]), s.cap * max(s.zoom[l], 1.) ** s.capg)

    def windows(s, l, ps):
        """unique windows of look l -> list of (image, y, x), index of the window of every poke"""
        d = s.L[l]; H, W = (int(round(v * ps / 14)) for v in d['size']); o = np.round(d['off'] * ps / 14).astype(int); u, inv = np.unique(np.concatenate([d['img'][:, None], o], 1), axis=0, return_inverse=True); return u, inv.reshape(-1), H, W

    def run(s, l, bb, fn, bs=24, P=12):
        """fn(u, f, th, tw, pokes B,P, edge B,P,4, cov B,P,T,N, index B,P (-1 = empty)) for every batch of windows of look l"""
        d = s.L[l]; ps = bb.ps; u, inv, H, W = s.windows(l, ps); th, tw = (int(v) for v in d['grid']); units = [(i, j[a:a + P]) for i in range(len(u)) for j in [np.flatnonzero(inv == i)] for a in range(0, len(j), P)]; units.sort(key=lambda q: (u[q[0]][0])); cache = {}
        for a in range(0, len(units), bs):
            g = units[a:a + bs]; m = max(len(j) for _, j in g); x = []
            for i, _ in g:
                im, y, c = u[i]
                if im not in cache: cache = {im: looks.rs(s.image(im, l), H, W)}
                x.append(cache[im][y:y + th * ps, c:c + tw * ps])
            t, f = bb(torch.from_numpy(np.stack(x)).to(dev).permute(0, 3, 1, 2).float() / 255); ix = np.full((len(g), m), -1); [ix.__setitem__((b, slice(0, len(j))), j) for b, (_, j) in enumerate(g)]; k = np.maximum(ix, 0); T = lambda v: torch.from_numpy(v[k]).to(dev); fn(t, f, th, tw, T(d['poke']), T(d['edge']).float(), T(d['cov']).float(), torch.from_numpy(ix).to(dev), T(d['tot']).float())
