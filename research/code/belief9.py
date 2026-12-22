"""Everything that is read off the belief, on the chain of the trusted look of the development sets: how close true and predicted value curves are to belief curves, sets of answers (exact, one by one, overlap rule), and questions
(value of information; halving, of equal rings the first or, as in our rule, the middle one; random ring; hull against multiplicative updates).   usage: belief9.py S DEVFILE STAGE2 [OUT.json]   (CPU; DEVFILE: readings kept by stage9.py)"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import HERE, ROOT, BIG
import sys, os, json, math; S, dv, nm = sys.argv[1:4]; os.environ['CUDA_VISIBLE_DEVICES'] = ''; sys.path[:0] = [HERE, HERE]; import torch, numpy as np, gh, torch.nn as nn, torch.nn.functional as F; torch.set_num_threads(8)
def part(f, a, b, ns): t = open(f'{HERE}/{f}.py').read(); exec(t[t.index(a):t.index(b)], ns); return ns
A9 = part('stage9', 'def lam(ks)', 'def balance', dict(nn=nn, torch=torch, math=math, gh=gh, F=F, dev='cpu')); E9 = part('engine9', 'def belief(', 'def load_across', dict(torch=torch, np=np, math=math, DOUBT=.1, dev='cpu')); belief, next_answer, best_question, plan = (E9[k] for k in ('belief', 'next_answer', 'best_question', 'plan')); OUT = BIG + '/out'; EPS = .1; R = {}; r1 = lambda x: round(100 * float(x), 2)
middle = lambda good, size: int(good[np.argmax(size[good] ** 2 >= size[good[0]] * size[good[-1]])])                                        # of several rings that do equally well the middle one on the log scale of sizes, as best_question does
if __name__ == '__main__':
    E = torch.load(f'{OUT}/{dv}.pt', map_location='cpu', weights_only=False); c = torch.load(f'{OUT}/{nm}.pt', map_location='cpu', weights_only=False); A = c['args']
    for st, d in E.items():
        n = len(d['q']); z, ks = d['zoom'], d['ks']; net = A9['Across'](int(A['d']), int(A['layers']), drop=A['drop'], din=d['z'].shape[-1], own=int(A['own']), twoheads=int(A['two']), bel=int(A.get('bel', 0)), imag=int(A.get('imag', 0))); net.load_state_dict(c['sd']); net.eval(); I = d['iou'][:, :, 0].float(); g = torch.arange(n)
        with torch.no_grad(): Q = torch.sigmoid(torch.cat([net({k: d[k][i:i + 64].float() for k in ('z', 'q', 'w')}, torch.ones(min(64, n - i), len(z), dtype=torch.bool), ks, z) for i in range(0, n, 64)]))
        P, Lam = belief(Q, ks); look = Q.amax(2).argmax(1); q, y, p, L, k_ = Q[g, look], I[g, look], P[g, look], Lam[look], ks[look]; dup = torch.diff(k_, dim=1, prepend=torch.zeros(n, 1, dtype=torch.long)) <= 0; live = ~dup; K = q.shape[1]; mean = lambda x: (x * live).sum(1) / live.sum(1)
        py = torch.cat([belief(y[i:i + 1, None], k_[i:i + 1])[0][:, 0] for i in range(n)]); o = dict(gap_true=float(mean(torch.einsum('nk,nkm->nm', py, L) - y).mean()), gap_pred=float(mean(torch.einsum('nk,nkm->nm', p, L) - q).mean()), chain_loses=float(1 - y.amax(1).mean()), mass_missing=float(1 - py.sum(1).mean()), support=float((p > 1e-3 * p.sum(1, keepdim=True)).sum(1).float().mean()))
        o['exact'] = [r1(y.gather(1, plan(p, L, m)).amax(1).mean()) for m in range(1, 9)]; first = q.masked_fill(dup, -1).argmax(1); have, got, o['gain'] = L[g, first], y[g, first], [r1(y[g, first].mean())]
        for _ in range(7): j = next_answer(p, L, have, dup); have = torch.maximum(have, L[g, j]); got = torch.maximum(got, y[g, j]); o['gain'].append(r1(got.mean()))
        u, got, o['overlap'] = q.masked_fill(dup, -1).clone(), torch.zeros(n), []
        for _ in range(8): j = u.argmax(1); got = torch.where(u[g, j] > -1, torch.maximum(got, y[g, j]), got); u = torch.where(L[g, j] >= .5, torch.full_like(u, -1), u); o['overlap'].append(r1(got.mean()))
        tot = I[:, 0, -1] * ks[0, -1] * z[look] ** 2; cov = y * (k_.float() + tot[:, None]) / (1 + y); dk = torch.diff(k_.float(), dim=1, prepend=torch.zeros(n, 1)); sh = (torch.diff(cov, dim=1, prepend=torch.zeros(n, 1)) / dk.clamp_min(1e-6)).clamp(0, 1).numpy(); up8 = A9['unmix'](Q, ks).float()[g, look]; size = k_.double().numpy(); LL = L.double().numpy(); Y = y.numpy(); D = dup.numpy(); start = first.numpy()
        for rule in ('value', 'halving', 'halving, middle', 'random', 'value, updates'):
            C = []
            for rep in range(4):
                rng = np.random.default_rng(rep); r = np.zeros((n, 4))
                for i in range(n):
                    b = (up8 if 'updates' in rule else p)[i].double().numpy(); closed = D[i].copy(); r[i, 0] = Y[i, start[i]]; at = start[i]
                    for t in range(1, 4):
                        tail = b[::-1].cumsum()[::-1] / b.sum(); op = np.flatnonzero(~closed & (tail > 1e-4) & (tail < 1 - 1e-4)); even = np.abs(tail[op] - .5); s = best_question(b, LL[i], size[i], closed)[0] if rule.startswith('value') else None if not len(op) else int(op[even.argmin()]) if rule == 'halving' else middle(op[even <= even.min() + 1e-3], size[i]) if rule == 'halving, middle' else int(rng.choice(op))
                        if s is None: r[i, t:] = Y[i, at]; break
                        closed[s] = True; yes = rng.random() < sh[i, s]; b = b * np.where((np.arange(K) >= s) == yes, 1 - EPS, EPS); at = int(np.where(D[i], -1, b @ LL[i]).argmax()); r[i, t] = Y[i, at]
                C.append(r.mean(0))
            o['ask, ' + rule] = [r1(v) for v in np.mean(C, 0)]
        R[st] = o; print(st, json.dumps(o), flush=True)
    json.dump(R, open(sys.argv[4] if len(sys.argv) > 4 else f'{OUT}/belief_{nm}.json', 'w'))
