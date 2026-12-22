"""Which of another system's masks moves with the clicked point?  V(A) = sum over looks l and stops k of p_lk IoU(A, region k of look l) / sum p: the expected IoU of mask A under the belief of a model that learned from video only (chain9.py),
for masks that it has never seen (prop2.py). The mask is put on the tokens of every look by exact area. For models that only give an answer T the choice is by IoU(A, T) on the 256 x 256 grid of the masks.
usage: pick9.py DIRS CHAIN_TAG SET MODEL...         DIRS: folders with the files, separated by a comma (the first takes the result)         -> value_{SET}_{MODEL}_{CHAIN_TAG}.npz: V (pokes x masks), W the same under the trusted look only, J IoU with the plain answer, idx"""
import sys, os, glob, time, numpy as np, torch; torch.set_num_threads(int(os.environ.get('THREADS', 4))); DIRS, tag, st = sys.argv[1].split(','), sys.argv[2], sys.argv[3]; K = 56


def files(stem): return next((f for f in (sorted(glob.glob(f'{d}/{stem}_p*.npz')) for d in DIRS) if f), [])


def load(stem, keys=None):
    F = [np.load(f, allow_pickle=True) for f in files(stem)]; assert F, stem; return [{k: f[k] for k in (keys or f.files)} for f in F]


def on_tokens(B, h, w, win, th, tw, ps):
    """share of every token that the mask covers, and the area of the whole mask in tokens of this look. B: n x 256 x 256 (0 or 1), of which h x w show the image; win: y, x, H, W of the look"""
    J = torch.nn.functional.pad(B.cumsum(1).cumsum(2), (1, 0, 1, 0)); y, x, H, W = (float(v) for v in win); ry, rx = ((torch.arange(th + 1, dtype=torch.double) * ps + y) / H * h).clamp(0, 256), ((torch.arange(tw + 1, dtype=torch.double) * ps + x) / W * w).clamp(0, 256)
    def at(J, r, d): i = r.floor().long().clamp(max=255); f = (r - i).reshape([-1 if k == d else 1 for k in range(3)]); return J.index_select(d, i) * (1 - f) + J.index_select(d, i + 1) * f
    k = at(at(J, ry, 1), rx, 2); s = k[:, 1:, 1:] - k[:, :-1, 1:] - k[:, 1:, :-1] + k[:, :-1, :-1]; unit = (h / H * ps) * (w / W * ps); return (s / unit).clamp(0, 1).reshape(len(B), -1), B.sum((1, 2)) / unit


def chains(st, tag):
    """-> one dict per poke (by index in the set)"""
    out = {}
    for f in load(f'chain_{st}_{tag}'):
        o = 0
        for i, j in enumerate(f['idx']):
            d = dict(T=f['T'][i], U=float(f['U'][i]), val=float(f['val'][i]), click=f['click'][i])
            if 'P' in f:
                c = []
                for l in range(f['P'].shape[1]): th, tw = (int(x) for x in f['grid'][i, l]); c.append((f['win'][i, l], th, tw, f['ring'][o:o + th * tw], f['P'][i, l])); o += th * tw
                d.update(looks=c, best=int(f['best'][i]), ps=int(f['ps']))
            out[int(j)] = d
    return out


def value(d, bits, hw):
    """bits: masks x 256 x 32 -> V, W, J"""
    B = torch.from_numpy(np.unpackbits(bits, axis=-1)).double(); h, w = float(hw[0]), float(hw[1]); r = torch.arange(256) + .5; B = B * (r < h)[:, None] * (r < w); n = len(B); T = np.unpackbits(d['T'], axis=-1).astype(bool); yy, xx = np.minimum((np.arange(256) + .5) / h * 256, 255).astype(int), np.minimum((np.arange(256) + .5) / w * 256, 255).astype(int); T = torch.from_numpy(T[yy][:, xx]) & (r < h)[:, None] & (r < w); b = B > 0; J = ((b & T).sum((1, 2)) / (b | T).sum((1, 2)).clamp_min(1)).numpy()
    if 'looks' not in d: return np.zeros(n), np.zeros(n), J
    V, W, tot = torch.zeros(n, dtype=torch.double), torch.zeros(n, dtype=torch.double), 0.
    for l, (win, th, tw, ring, p) in enumerate(d['looks']):
        s = float(p.sum())
        if s <= 0: continue
        x, area = on_tokens(B, h, w, win, th, tw, d['ps']); k = torch.from_numpy(np.minimum(ring, K).astype(np.int64)); c = torch.zeros(n, K + 1, dtype=torch.double).index_add_(1, k, x)[:, :K].cumsum(1); t = torch.zeros(K + 1, dtype=torch.double).index_add_(0, k, torch.ones(len(k), dtype=torch.double))[:K].cumsum(0); e = (c / (t[None] + area[:, None] - c).clamp_min(1e-6) * torch.from_numpy(p.astype(np.float64))).sum(1); V += e; tot += s
        if l == d['best']: W = e / s
    return (V / max(tot, 1e-9)).numpy(), W.numpy(), J


if __name__ == '__main__':
    t0 = time.time(); D = chains(st, tag)
    for model in sys.argv[4:]:
        out = [[], [], [], []]; miss = 0
        for f in load(f'prop_{st}_{model}', ('B', 'H', 'idx', 'click')):
            for i, j in enumerate(f['idx']):
                d = D.get(int(j))
                if d is None: miss += 1; continue
                assert np.allclose(d['click'], f['click'][i]), (st, model, j); v = value(d, f['B'][i], f['H'][i]); out[0].append(int(j)); [out[k + 1].append(v[k]) for k in range(3)]
        assert not miss, f'{miss} pokes without a chain'; o = np.argsort(out[0]); f_ = f'{DIRS[0]}/value_{st}_{model}_{tag}.npz'; np.savez(f_, idx=np.array(out[0])[o], **{k: np.array(v, np.float32)[o] for k, v in zip('VWJ', out[1:])}); print(f'{st} {model} {tag}: {len(o)} pokes, {time.time() - t0:.0f}s', flush=True)
