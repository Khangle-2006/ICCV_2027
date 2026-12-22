"""Further answers when only the looks chosen by the belief are there, or all of them; belief of the trusted look, average belief of the looks (chain level).   several9.py S DEVFILE STAGE2   (through oncpu.py; needs the table of looks9.py and the curve in the stage-2 file)"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import HERE, ROOT, BIG
import sys, json; S, dv, nm = sys.argv[1:4]; sys.path.insert(0, HERE); import torch, numpy as np, engine9 as e9; O = BIG + '/out'; E = torch.load(f'{O}/{dv}.pt', map_location='cpu', weights_only=False); T = torch.load(f'{O}/table_{dv}_{nm}.pt', map_location='cpu', weights_only=False); c = torch.load(f'{O}/{nm}.pt', map_location='cpu', weights_only=False)['legible']; R = {}
for st, d in E.items():
    Tq = T[st].float() if torch.is_tensor(T[st]) else torch.stack([torch.as_tensor(x).float() if x is not None else torch.zeros_like(torch.as_tensor(T[st][15]).float()) for x in T[st]]); ks, zo = d['ks'], d['zoom'].float(); I = d['iou'][:, :, 0].float(); B, L, K = I.shape; g = torch.arange(B); one = int((zo - 1).abs().argmin()); dup = torch.diff(ks, dim=1, prepend=torch.zeros_like(ks[:, :1])) <= 0; pw = 2 ** torch.arange(L); cov = torch.stack([(ks.float() / zo[:, None] ** 2) * z ** 2 for z in zo]); H = e9.holds(torch.as_tensor(c), cov)   # H[z, l, k]
    def at(seen): q = Tq[(seen * pw).sum(1), g].masked_fill(dup[None], 0); return torch.where(seen[..., None], q, torch.zeros_like(q))
    seen = (torch.arange(L)[None] == one).expand(B, L).clone()
    for _ in range(L - 1):
        q = at(seen); p = e9.belief(q, ks)[0]; l = q.amax(2).argmax(1); V = torch.einsum('bk,zbk->bz', p[g, l], H[:, l]) / p[g, l].sum(1, keepdim=True).clamp_min(1e-9); w, j = V.masked_fill(seen, -1).max(1); go = (w > V[g, l]) & (w > 0)
        if not go.any(): break
        seen[g[go], j[go]] = True
    a = (ks.double() / zo[:, None].double() ** 2).reshape(-1); La = (torch.minimum(a[:, None], a[None]) / torch.maximum(a[:, None], a[None])).float(); near = (a.log()[:, None] - a.log()[None]).abs() < .12; dead = dup.reshape(-1)
    for nme, se, pool in (('looks chosen, trusted look', seen, 0), ('looks chosen, average belief', seen, 1), ('all looks, trusted look', torch.ones_like(seen), 0), ('all looks, average belief', torch.ones_like(seen), 1)):
        q = at(se); p = e9.belief(q, ks)[0]; l = q.amax(2).argmax(1); w = se.float() / se.sum(1, keepdim=True) if pool else torch.nn.functional.one_hot(l, L).float(); P = (p * w[..., None]).reshape(B, -1); Q, J = q.reshape(B, -1), I.reshape(B, -1); D = dead[None] | ~se[..., None].expand(-1, -1, K).reshape(B, -1)
        if pool: f = (P @ La).masked_fill(D, -1).argmax(1); f = Q.masked_fill(D | ~near[f], -1).argmax(1); R.setdefault('first by the average belief, ' + nme.split(',')[0], []).append([100 * float(J[g, f].mean())] * 8 + [float(se.sum(1).float().mean())])
        j = Q.masked_fill(D, -1).argmax(1); have = La[j]; got = J[g, j]; s = [got.mean()]; tr = [Q[g, j].mean()]
        for _ in range(7): j = e9.next_answer(P, La[None].expand(B, -1, -1), have, D); j = Q.masked_fill(D | ~near[j], -1).argmax(1); have = torch.maximum(have, La[j]); got = torch.maximum(got, J[g, j]); s.append(got.mean())
        if pool:                                                                                                                                  # the usual rule: the best value among regions that overlap less than half with every earlier answer
            u = Q.masked_fill(D, -1).clone(); got2 = torch.zeros(B); s2 = []
            for _ in range(8): j = u.argmax(1); got2 = torch.where(u[g, j] > -1, torch.maximum(got2, J[g, j]), got2); u = torch.where(La[j] >= .5, torch.full_like(u, -1), u); s2.append(got2.mean())
            R.setdefault('overlap below one half, ' + nme.split(',')[0], []).append([100 * float(x) for x in s2] + [float(se.sum(1).float().mean())])
        R.setdefault(nme, []).append([100 * float(x) for x in s] + [float(se.sum(1).float().mean())])
    print(st, flush=True)
for n, v in R.items(): v = np.array(v); print(f'{n:30s} looks {v[:, -1].round(2).tolist()} | best of 1 2 3 4 6 8: mean', v[:, [0, 1, 2, 3, 5, 7]].mean(0).round(2).tolist(), '| three', v[:, 2].round(1).tolist(), 'four', v[:, 3].round(1).tolist(), flush=True)
json.dump({n: dict(looks=[x[-1] for x in v], iou=[x[:-1] for x in v]) for n, v in R.items()}, open(f'{O}/several_{nm}.json', 'w'))
