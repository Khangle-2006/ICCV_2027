"""Is the ambiguity nested in the world?  (a) video: the region that moves with the same poked token at four different times around the same frame;
(b) SpelkeBench dev: annotated segments that overlap. Containment = |A & B| / min(|A|, |B|).   usage: nested.py S"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import HERE, ROOT, BIG
import sys; S = sys.argv[1]; sys.path[:0] = [HERE, HERE]; import numpy as np, torch, gh; h5py = __import__('h5py') if __import__('importlib').util.find_spec('h5py') else None; from aug4 import cells; torch.cuda.set_per_process_memory_fraction(.2); dev = 'cuda'; torch.manual_seed(0); C = cells(S, 'p1'); mv = torch.nonzero(C['pw'].sum(1) > 0)[:, 0]; T, Z = [], []; KEEP = []
import torch.nn.functional as F
def pool(y, v): w = 1 / v.clamp_min(1e-3); W = F.avg_pool2d(w, 2); b, H = v.shape[:2]; m = F.avg_pool2d((y * w[:, :, None]).reshape(b, 2 * H, 64, 64), 2).reshape(b, H, 2, 32, 32) / W[:, :, None]; up = m.repeat_interleave(2, -1).repeat_interleave(2, -2); return m, 1 / W + F.avg_pool2d(((y - up) ** 2).mean(2) * w, 2) / W
for a in range(0, len(mv), 32):
    i = mv[a:a + 32]; y, v = C['y'][i].to(dev).float().permute(0, 1, 4, 2, 3), C['v'][i].to(dev).float(); m, V = pool(y, v); b, H = V.shape[:2]; m = m.permute(0, 1, 3, 4, 2).reshape(b, H, 1024, 2); V = V.reshape(b, H, 1024); pk = torch.multinomial(C['pw'][i].to(dev) + 1e-12, 4, replacement=True); R = []
    for h in range(H): l, on = gh.evidence(m[:, h:h + 1], V[:, h:h + 1], pk); l = gh.connect(l, pk, 32, 32); R.append(((l > 1) & on[..., None].bool(), (l < -1)))
    for p in range(H):
        for q in range(p + 1, H):
            A, B = R[p][0].float(), R[q][0].float(); known = (R[p][0] | R[p][1]) & (R[q][0] | R[q][1]); A, B = A * known, B * known; n1, n2 = A.sum(-1), B.sum(-1); ok = (torch.minimum(n1, n2) >= 8); s = (A * B).sum(-1); T.append(torch.stack([s / torch.minimum(n1, n2), s / (n1 + n2 - s), torch.maximum(n1, n2) / torch.minimum(n1, n2)], -1)[ok].cpu()); big, sm = torch.where((n1 >= n2)[..., None], A, B), torch.where((n1 >= n2)[..., None], B, A); dis = ok & (s / (n1 + n2 - s) < .75); KEEP.append((big[dis].cpu(), sm[dis].cpu(), pk[dis].cpu()))
T = torch.cat(T).numpy(); d = T[:, 1] < .75; print(f'(a) video: {len(T)} pairs of times with the same poke; containment mean {T[:, 0].mean():.3f}, share above 0.9: {(T[:, 0] > .9).mean():.3f}; above 0.8: {(T[:, 0] > .8).mean():.3f}'); print(f'    pairs that disagree (IoU < 0.75): {d.mean():.3f} of all; there containment mean {T[d, 0].mean():.3f}, above 0.9: {(T[d, 0] > .9).mean():.3f}, above 0.8: {(T[d, 0] > .8).mean():.3f}; size ratio median {np.median(T[d, 2]):.2f}')
big, sm, pk = (torch.cat(q).numpy() for q in zip(*KEEP)); rng = np.random.default_rng(0); nb, ns = big.sum(1), sm.sum(1); out = []
def move(m, a, b):
    """shape m (flat 32 x 32) moved so that its poke a lands on b"""
    M = m.reshape(32, 32); dy, dx = b // 32 - a // 32, b % 32 - a % 32; o = np.zeros_like(M); ys, xs = np.nonzero(M); y, x = ys + dy, xs + dx; k = (y >= 0) & (y < 32) & (x >= 0) & (x < 32); o[y[k], x[k]] = 1; return o.reshape(-1)
for i in range(len(big)):                                                                          # the same smaller region against a region of similar size from another clip, moved to the same poke
    c = np.flatnonzero((np.abs(np.log(nb / nb[i])) < .2) & (np.arange(len(nb)) != i)); 
    if len(c): B = move(big[(j := rng.choice(c))], pk[j], pk[i]); out.append((B * sm[i]).sum() / sm[i].sum())
out = np.array(out); print(f'    chance: the same small region inside a region of the same size from another clip (pokes aligned): containment mean {out.mean():.3f}, above 0.9: {(out > .9).mean():.3f}, above 0.8: {(out > .8).mean():.3f} ({len(out)})')
np.savez(S + '/r5/nested.npz', contain=T[:, 0], iou=T[:, 1], ratio=T[:, 2], chance=out)
f = h5py.File(S + '/data/spelke_bench.h5', 'r'); z = np.load(S + '/r5/spelke_split.npz'); out = []
for k, dv in zip(sorted(f.keys()), z['dev']):
    if not dv: continue
    s = f[k]['segment'][:]; s = (s > .5 * s.reshape(len(s), -1).max(1)[:, None, None]).reshape(len(s), -1).astype(np.float32); I = s @ s.T; n = s.sum(1)
    for i in range(len(s)):
        for j in range(i + 1, len(s)):
            if I[i, j] > .05 * min(n[i], n[j]): out.append((I[i, j] / min(n[i], n[j]), I[i, j] / (n[i] + n[j] - I[i, j])))
o = np.array(out); print(f'(b) SpelkeBench dev: {len(o)} pairs of segments that overlap by more than 5 % of the smaller; containment mean {o[:, 0].mean():.3f}, above 0.9: {(o[:, 0] > .9).mean():.3f}, above 0.8: {(o[:, 0] > .8).mean():.3f}')
