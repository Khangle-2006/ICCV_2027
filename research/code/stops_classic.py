"""The untrained chain with the classical stops that need no training: does LIGH's lead over "the same growth without training" come from a weak stop of the control?
Rules (the look is chosen as for the threshold: the closest one in which the region is not cut by the window):
 level    every token with R above one level that was tuned on the development sets (the control of the paper)
 cond     the stop whose region has the least conductance, cut(S) / min(vol S, vol rest), on the same springs
 gap, lgap    the largest fall of R (of log R) between two consecutive tokens of the order, from two tokens on
 otsu, lotsu  Otsu's threshold on R (on log R): the split with the largest variance between the two classes
usage: stops_classic.py S READER SET [part nparts]      env MAX RES FRAC BS CAP=256 SEALED RULES=level,cond,..        -> chain_{SET}_{rule}_p{part}.npz in the format of chain9m.py (T: the answer, 256 x 256 bits; U: its IoU)"""
import sys, os, time; S, rd, st = sys.argv[1:4]; part, np_ = (int(sys.argv[4]), int(sys.argv[5])) if len(sys.argv) > 5 else (0, 1); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); OUT = os.environ.get('RES', S + '/r5'); os.environ.setdefault('KK_ROOT', S + '/r3work'); mx = int(os.environ.get('MAX', 10 ** 9)); sys.argv = [sys.argv[0], S, rd, st]
import numpy as np, torch, cv2, engine9 as e9, sets5, clicksets; torch.cuda.set_per_process_memory_fraction(float(os.environ.get('FRAC', '.2'))); dev = 'cuda'; t0 = time.time(); RULES = os.environ.get('RULES', 'level,cond,gap,lgap,otsu,lotsu').split(','); LEVEL = .1653
I, im, M, C, grp = clicksets.load(S, st, mx); im = np.asarray(im); m = e9.Model(S, rd)
g_ = {}; [g_.setdefault((I[im[j]].shape[:2], M[j].shape), []).append(j) for j in range(len(M))]; BS = int(os.environ.get('BS', 8)); B_ = [(ms, q[a:a + BS]) for (sh, ms), q in g_.items() for a in range(0, len(q), BS)][part::np_]; mine = np.sort(np.concatenate([js for _, js in B_])).astype(int); n = len(mine); pos = {j: i for i, j in enumerate(mine)}


def tokens(rule, R):
    """number of tokens of the region, from the sorted response (B x N, falling)"""
    if rule == 'level': return (R > LEVEL).sum(1).clamp_min(1)
    x = R.clamp_min(1e-9).log() if rule[0] == 'l' else R; N = x.shape[1]; i = torch.arange(1, N, device=x.device, dtype=x.dtype)
    if rule.endswith('gap'): d = x[:, :-1] - x[:, 1:]; d[:, 0] = -1; return d.argmax(1) + 1
    c = x.cumsum(1); a, b = c[:, :-1] / i, (c[:, -1:] - c[:, :-1]) / (N - i); return (i * (N - i) * (a - b) ** 2).argmax(1) + 1


def conductance(r, W):
    """conductance of every region of the chain -> B x K"""
    K = len(r['ks']); Z = (r['shell'].long()[:, :, None] <= torch.arange(K, device=dev)[None, None]).to(W.dtype); deg = W.sum(-1); vol = torch.einsum('bn,bnk->bk', deg, Z); ins = torch.einsum('bnk,bnk->bk', Z, W @ Z); return (vol - ins) / torch.minimum(vol, deg.sum(1, keepdim=True) - vol).clamp_min(1e-9)


R = {r: dict(T=np.zeros((n, 256, 32), np.uint8), U=np.zeros(n, np.float32), val=np.zeros(n, np.float32), size=np.zeros(n, np.float32)) for r in RULES}; done = 0
for ms, js in B_:
    with torch.no_grad():
        s = m.start(I, im[js], [[C[j]] for j in js]); g = m.read(s); B = len(js); t = torch.from_numpy(np.stack([np.ascontiguousarray(M[j]) for j in js])).to(dev); known, t = t != -1, t == 1; ok = torch.stack([torch.from_numpy(l['ok']).to(dev) for l in s['L']], 1); stops = {r: [] for r in RULES}
        for l, r in zip(s['L'], g):
            o = r['R'].double().sort(1, descending=True)[0]; lk = r['ks'].float().log()
            for a in RULES: stops[a].append(conductance(r, l['W'][l['i']].float()).argmin(1) if a == 'cond' else (lk[None] - tokens(a, o).float().log()[:, None]).abs().argmin(1))
        for a in RULES:
            best = torch.zeros(B, 2, dtype=torch.long, device=dev); fin = torch.zeros(B, dtype=torch.bool, device=dev)
            for i in reversed(range(len(g))): k = stops[a][i]; cut = g[i]['w'][torch.arange(B), k, -1] > 0; q = ok[:, i] & (~cut if i else torch.ones_like(cut)) & ~fin; best[q] = torch.stack([torch.full_like(k, i), k], 1)[q]; fin |= q
            pot, W = m.pixels(s, g, best[:, 0], best[:, 1]); X = m.to_frame(pot, W, *ms) > 0; u = ((X & t & known).sum((1, 2)) / ((X | t) & known).sum((1, 2)).clamp_min(1)).cpu().numpy(); x = X.cpu().numpy()
            for b, j in enumerate(js): i = pos[j]; R[a]['U'][i] = u[b]; R[a]['size'][i] = x[b].mean(); R[a]['T'][i] = np.packbits(cv2.resize(x[b].astype(np.float32), (256, 256), interpolation=cv2.INTER_AREA if max(ms) > 256 else cv2.INTER_LINEAR) > .5, axis=-1)
    done += B
    if done // 400 != (done - B) // 400: print(f'   {done}/{n} {time.time() - t0:.0f}s', flush=True)
grp = np.asarray(grp); w = np.full(n, 1 / n)
if st.startswith(('fbms', 'motion')): _, i, c = np.unique(grp[mine], return_inverse=True, return_counts=True); w = 1 / c[i] / len(c)
for a in RULES: np.savez_compressed(f'{OUT}/chain_{st}_{a}_p{part}.npz', **R[a], idx=mine, im=im[mine], group=grp[mine], click=np.array([C[j][:2] for j in mine]))
print(f'{st} {n} pokes |', ' '.join(f'{a} {100 * (w * R[a]["U"]).sum():.1f} (size {100 * np.median(R[a]["size"]):.1f} %)' for a in RULES), f'| {time.time() - t0:.0f}s peak {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB', flush=True)
