"""One belief for all looks: the beliefs of the looks, weighted, on one scale of sizes. Which weights, and does it also help the first answer?   pool9.py S DEVFILE STAGE2   (through oncpu.py; needs the table of looks9.py)"""
import sys; S, dv, nm = sys.argv[1:4]; sys.path.insert(0, S + '/r5/code'); import torch, numpy as np, engine9 as e9; O = '<LIGH_BIG>/out'; E = torch.load(f'{O}/{dv}.pt', map_location='cpu', weights_only=False); T = torch.load(f'{O}/table_{dv}_{nm}.pt', map_location='cpu', weights_only=False)
R = {}
for st, d in E.items():
    q = T[st][15].float(); ks, zo = d['ks'], d['zoom'].float(); I = d['iou'][:, :, 0].float(); B, L, K = q.shape; g = torch.arange(B); dup = (torch.diff(ks, dim=1, prepend=torch.zeros_like(ks[:, :1])) <= 0); q = q.masked_fill(dup[None], 0); p = e9.belief(q, ks)[0]; a = (ks.double() / zo[:, None].double() ** 2).reshape(-1); La = (torch.minimum(a[:, None], a[None]) / torch.maximum(a[:, None], a[None])).float(); near = (a.log()[:, None] - a.log()[None]).abs() < .12; dead = dup.reshape(-1); Q, J = q.reshape(B, -1), I.reshape(B, -1); top = q.amax(2); first = Q.argmax(1); lg = torch.logit(top.clamp(1e-4, 1 - 1e-4))
    def look(j): return (Q.masked_fill(dead[None] | ~near[j], -1)).argmax(1)
    for nme, w in [('trusted look only', torch.nn.functional.one_hot(top.argmax(1), L).float())] + [(f'softmax {t} x logit', torch.softmax(t * lg, 1)) for t in (0, 1, 2, 4, 8, 16)] + [('value', top / top.sum(1, keepdim=True))]:
        P = (p * w[..., None]).reshape(B, -1); V = P @ La; o = []
        j = V.masked_fill(dead[None], -1).argmax(1); o.append(J[g, j].mean()); o.append(J[g, look(j)].mean())                                               # first answer by the pooled belief: that stop, or the best reading of that size
        have = La[first]; got = J[g, first]; s = [got.mean()]
        for _ in range(5): j = look(e9.next_answer(P, La[None].expand(B, -1, -1), have, dead[None].expand(B, -1))); have = torch.maximum(have, La[j]); got = torch.maximum(got, J[g, j]); s.append(got.mean())
        R.setdefault(nme, []).append([100 * float(x) for x in o + s])
    print(st, flush=True)
for n, v in R.items(): v = np.array(v); print(f'{n:22s} first answer by the pooled belief: {v[:, 0].round(1).tolist()} {v[:, 0].mean():.2f}, read in the best look {v[:, 1].round(1).tolist()} {v[:, 1].mean():.2f} | first by value, best of 1 2 3 4 6:', v[:, [2, 3, 4, 5, 7]].mean(0).round(2).tolist(), 'of 4 per set', v[:, 5].round(1).tolist(), flush=True)
