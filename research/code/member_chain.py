"""The belief test of member9.py from stored chains (chain9.py): the same numbers, without running the network again.
usage: member_chain.py S DIRS CHAIN_TAG SET [SUBSET]        SUBSET new: of spelke_all only the 400 images that were not developed on, under the name spelke          env MAX RES SEALED=open      -> member_{SET}_{TAG}_p0.npz"""
import sys, os, time; S, DIRS, tag, st = sys.argv[1:5]; sub = sys.argv[5] if len(sys.argv) > 5 else ''; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); os.environ.setdefault('KK_ROOT', S + '/r3work'); OUT = os.environ.get('RES', S + '/r5/exp/member'); sys.argv = [sys.argv[0], DIRS, tag, st]
import numpy as np, pick9, clicksets; t0 = time.time(); K = pick9.K; D = {}
for f in pick9.load(f'chain_{st}_{tag}'):
    o = 0
    for i, j in enumerate(f['idx']):
        n = [int(a) * int(b) for a, b in f['grid'][i]]; l = int(f['best'][i]); a = o + sum(n[:l]); D[int(j)] = (l, f['ring'][a:a + n[l]], f['win'][i, l], f['grid'][i, l], f['P'][i, l], f['q'][i, l], int(f['ps'])); o += sum(n)
I, im, M, C, grp = clicksets.load(S, st, int(os.environ.get('MAX', 10 ** 9))); im, grp = np.asarray(im), np.asarray(grp); js = np.arange(len(M)); assert sorted(D) == js.tolist(), (len(D), len(M)); name = st
if sub == 'new': import official; z = np.load(f'{S}/r5/spelke_split.npz'); dev = set(z['key'][z['dev']].tolist()); key = [d[0] for d in official.load(S, 'all')]; js = np.array([j for j in js if key[im[j]] not in dev]); name = 'spelke'; assert len(js) == 1865, len(js)
n = len(js); R = {k: np.zeros((n, K), np.float32) for k in ('tail', 'share', 'dec', 'size')} | {k: np.zeros(n, np.float32) for k in ('unit', 't', 'win', 'val', 'iou')}; o = (np.arange(4) + .5) / 4
for i, j in enumerate(js):
    l, ring, (y, x, H, W), (th, tw), p, q, ps = D[int(j)]; ms = M[j].shape; th, tw = int(th), int(tw); r = ((np.arange(th)[:, None] + o) * ps + y).reshape(-1) / H; c = ((np.arange(tw)[:, None] + o) * ps + x).reshape(-1) / W; ok = np.outer((r >= 0) & (r < 1), (c >= 0) & (c < 1)); T = M[j][np.clip((r * ms[0]).astype(int), 0, ms[0] - 1)][:, np.clip((c * ms[1]).astype(int), 0, ms[1] - 1)]
    cell = lambda u: u.reshape(th, 4, tw, 4).mean((1, 3)).reshape(-1); on, off = cell((T == 1) & ok), cell((T == 0) & ok); k = ring.astype(int); f = k < K; A, B = np.bincount(k[f], on[f], K), np.bincount(k[f], off[f], K); N = np.bincount(k[f], minlength=K).astype(float); w = p.astype(float) / max(p.sum(), 1e-9); tok = ps ** 2 / (H * W); t = (M[j] == 1).mean() / tok; cs = int(q.argmax()); hit, size = A[:cs + 1].sum(), (A + B)[:cs + 1].sum()
    R['tail'][i], R['share'][i], R['dec'][i], R['size'][i] = w[::-1].cumsum()[::-1], A / np.maximum(A + B, 1e-9), (A + B) / np.maximum(N, 1), N.cumsum(); R['unit'][i], R['t'][i], R['win'][i], R['val'][i], R['iou'][i] = tok, t, l, q.max(), hit / max(size + t - hit, 1e-9)
g = grp[js]; idx = np.arange(n) if sub else js; os.makedirs(OUT, exist_ok=True); np.savez(f'{OUT}/member_{name}_{tag}_p0.npz', **R, group=g, idx=idx); print(f'{name} {tag}: {n} pokes | expects {100 * R["val"].mean():.1f}, reaches {100 * R["iou"].mean():.1f} (tokens) | {time.time() - t0:.0f}s', flush=True)
