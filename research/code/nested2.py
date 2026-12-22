"""Are the answers for one point nested in the world?  The region that moves with the same token at different moments around the same frame, in the clips of given parts (all on the processor).
Per anchor frame 4 tokens are drawn as in training among those that move; at each of the frame pairs of the anchor the region is the set of tokens with l > 1 (gh.evidence, gh.connect); a pair of moments is compared on the tokens that
are decided (|l| > 1) at BOTH moments, so that a token on which one of them is silent never counts; regions of at least 8 tokens.
Reported for the pairs that differ (IoU below a cut): the share whose smaller region lies inside the larger one to at least 90 %, with 95 % intervals by clip, and two kinds of chance for the same pairs:
 other  : the larger region is replaced by one of the same size (within 20 %) from another clip, moved so that its point falls on the same token;
 disc   : the larger region is replaced by a disc of the same area that contains the point at a random place inside it.
usage: nested2.py S OUT.json NAME=part,part..."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import HERE, ROOT, BIG
import sys, json, time; S, out = sys.argv[1:3]; sys.path[:0] = [HERE, HERE]; import numpy as np, torch, torch.nn.functional as F, gh; from aug4 import cells; t0 = time.time(); Q = {}; yy, xx = np.mgrid[:32, :32]


def pool(y, v): w = 1 / v.clamp_min(1e-3); W = F.avg_pool2d(w, 2); b, H = v.shape[:2]; m = F.avg_pool2d((y * w[:, :, None]).reshape(b, 2 * H, 64, 64), 2).reshape(b, H, 2, 32, 32) / W[:, :, None]; up = m.repeat_interleave(2, -1).repeat_interleave(2, -2); return m, 1 / W + F.avg_pool2d(((y - up) ** 2).mean(2) * w, 2) / W


def move(m, a, b):
    M = m.reshape(32, 32); dy, dx = b // 32 - a // 32, b % 32 - a % 32; o = np.zeros_like(M); ys, xs = np.nonzero(M); y, x = ys + dy, xs + dx; k = (y >= 0) & (y < 32) & (x >= 0) & (x < 32); o[y[k], x[k]] = 1; return o.reshape(-1)


for arg in sys.argv[3:]:
    name, parts = arg.split('='); g = torch.Generator().manual_seed(0); A_, B_, P_, K_, N_ = [], [], [], [], 0
    for p in parts.split(','):
        C = cells(S, p, dev='cpu'); mv = torch.nonzero(C['pw'].sum(1) > 0)[:, 0]
        for a in range(0, len(mv), 32):
            i = mv[a:a + 32]; y, v = C['y'][i].float().permute(0, 1, 4, 2, 3), C['v'][i].float(); m, V = pool(y, v); b, H = V.shape[:2]; m = m.permute(0, 1, 3, 4, 2).reshape(b, H, 1024, 2); V = V.reshape(b, H, 1024); pk = torch.multinomial(C['pw'][i].float() + 1e-12, 4, replacement=True, generator=g); R = []; clip = torch.from_numpy(np.asarray(C['clip'])[i.numpy()].astype(np.int64) + 100000 * int(p[1:]))[:, None].expand(-1, 4)
            for h in range(H): l, on = gh.evidence(m[:, h:h + 1], V[:, h:h + 1], pk); l = gh.connect(l, pk, 32, 32); R.append(((l > 1) & on[..., None].bool(), (l < -1)))
            for s in range(H):
                for q in range(s + 1, H): known = (R[s][0] | R[s][1]) & (R[q][0] | R[q][1]); A, B = (R[s][0] & known), (R[q][0] & known); ok = torch.minimum(A.sum(-1), B.sum(-1)) >= 8; A_.append(A[ok]); B_.append(B[ok]); P_.append(pk[ok]); K_.append(clip[ok])
    A, B, P, K = (torch.cat(v).numpy() for v in (A_, B_, P_, K_)); n1, n2 = A.sum(1), B.sum(1); sw = n1 < n2; big, sm = np.where(sw[:, None], B, A).astype(np.uint8), np.where(sw[:, None], A, B).astype(np.uint8); nb, ns = big.sum(1).astype(float), sm.sum(1).astype(float); I = (big & sm).sum(1); iou = I / (nb + ns - I); con = I / ns; rng = np.random.default_rng(0); r = dict(pairs=len(A), clips=len(np.unique(K)), moments=H)
    dif = iou < .75; lg = np.log(nb); o1, o2 = np.full(len(A), np.nan), np.full(len(A), np.nan)
    for i in np.flatnonzero(dif):
        c = np.flatnonzero((np.abs(lg - lg[i]) < .2) & (K != K[i]))
        if len(c): j = rng.choice(c); o1[i] = (move(big[j], P[j], P[i]) & sm[i]).sum() / ns[i]
        rad = np.sqrt(nb[i] / np.pi); rho, th = rad * np.sqrt(rng.random()), 2 * np.pi * rng.random(); cy, cx = P[i] // 32 + rho * np.sin(th), P[i] % 32 + rho * np.cos(th); d = ((yy - cy) ** 2 + (xx - cx) ** 2).reshape(-1); e = np.zeros(1024, np.uint8); e[np.argsort(d, kind='stable')[:int(nb[i])]] = 1; o2[i] = (e & sm[i]).sum() / ns[i]
    def share(x, k): u, q = np.unique(K[k], return_inverse=True); s, n = np.bincount(q, x[k]), np.bincount(q); w = rng.integers(0, len(u), (2000, len(u))); return [100 * float(x[k].mean()), *(100 * np.percentile(s[w].sum(1) / n[w].sum(1), [2.5, 97.5])).tolist()]
    r['differ'] = 100 * float(dif.mean()); r['ratio'] = float(np.median(nb[dif] / ns[dif])); r['differ clips'] = len(np.unique(K[dif])); r['cuts'] = {f'{c:.2f}/{t:.2f}': [int((iou < c).sum()), *share((con >= t).astype(float), iou < c)] for c in (.6, .75, .9) for t in (.8, .9, .95)}; r['inside'] = share((con >= .9).astype(float), dif); r['n differ'] = int(dif.sum())
    r['other'] = share((o1 >= .9).astype(float), dif & np.isfinite(o1)); r['disc'] = share((o2 >= .9).astype(float), dif); Q[name] = r; print(name, json.dumps(r, default=float), f'{time.time() - t0:.0f}s', flush=True)
json.dump(Q, open(out, 'w'), indent=1, default=float)
