"""Further answers on the development sets when the belief is flattened: p -> (1-g) p + g * (flat in log size over the live stops of the looks taken). Question: does LIGH lose with many answers because it is too sure?
several_broad.py S DEVFILE STAGE2 (through oncpu.py); exploratory, the locked rule is g = 0"""
import sys, json; S, dv, nm = sys.argv[1:4]; sys.path.insert(0, S + '/r5/code'); import torch, numpy as np, engine9 as e9; O = '<LIGH_BIG>/out'; E = torch.load(f'{O}/{dv}.pt', map_location='cpu', weights_only=False); T = torch.load(f'{O}/table_{dv}_{nm}.pt', map_location='cpu', weights_only=False); c = torch.load(f'{O}/{nm}.pt', map_location='cpu', weights_only=False)['legible']; R = {}
for st, d in E.items():
    Tq = T[st].float() if torch.is_tensor(T[st]) else torch.stack([torch.as_tensor(x).float() if x is not None else torch.zeros_like(torch.as_tensor(T[st][15]).float()) for x in T[st]]); ks, zo = d['ks'], d['zoom'].float(); I = d['iou'][:, :, 0].float(); B, L, K = I.shape; g = torch.arange(B); one = int((zo - 1).abs().argmin()); dup = torch.diff(ks, dim=1, prepend=torch.zeros_like(ks[:, :1])) <= 0; pw = 2 ** torch.arange(L); cov = torch.stack([(ks.float() / zo[:, None] ** 2) * z ** 2 for z in zo]); H = e9.holds(torch.as_tensor(c), cov)
    def at(seen): q = Tq[(seen * pw).sum(1), g].masked_fill(dup[None], 0); return torch.where(seen[..., None], q, torch.zeros_like(q))
    seen = (torch.arange(L)[None] == one).expand(B, L).clone()
    for _ in range(L - 1):
        q = at(seen); p = e9.belief(q, ks)[0]; l = q.amax(2).argmax(1); w0 = seen.float() / seen.sum(1, keepdim=True); V = torch.einsum('bl,blk,zlk->bz', w0, p, H); w, j = V.masked_fill(seen, -1).max(1); go = (w > V[g, l]) & (w > 0)
        if not go.any(): break
        seen[g[go], j[go]] = True
    a = (ks.double() / zo[:, None].double() ** 2).reshape(-1); La = (torch.minimum(a[:, None], a[None]) / torch.maximum(a[:, None], a[None])).float(); near = (a.log()[:, None] - a.log()[None]).abs() < .12; dead = dup.reshape(-1)
    q = at(seen); p = e9.belief(q, ks)[0]; w = seen.float() / seen.sum(1, keepdim=True); P0 = (p * w[..., None]).reshape(B, -1); Q, J = q.reshape(B, -1), I.reshape(B, -1); D = dead[None] | ~seen[..., None].expand(-1, -1, K).reshape(B, -1)
    # weight of every live stop in a belief that is flat in log area: each look spreads the same mass evenly over its live stops (they are log spaced)
    live = (~D).float(); F = live / live.sum(1, keepdim=True).clamp_min(1)
    for gam in (0, .1, .2, .3, .5, .7, 1.):
        P = (1 - gam) * P0 + gam * F * P0.sum(1, keepdim=True); j = Q.masked_fill(D, -1).argmax(1); have = La[j]; got = J[g, j]; s = [got.mean()]
        for _ in range(7): j = e9.next_answer(P, La[None].expand(B, -1, -1), have, D); j = Q.masked_fill(D | ~near[j], -1).argmax(1); have = torch.maximum(have, La[j]); got = torch.maximum(got, J[g, j]); s.append(got.mean())
        R.setdefault(gam, []).append([100 * float(x) for x in s])
for n, v in R.items(): v = np.array(v); print(f'flat share {n}: best of 1 2 3 4 6 8: mean', v[:, [0, 1, 2, 3, 5, 7]].mean(0).round(2).tolist(), '| by set three', v[:, 2].round(1).tolist(), 'six', v[:, 5].round(1).tolist(), flush=True)
