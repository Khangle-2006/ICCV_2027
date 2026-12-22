"""Which look next, and when to stop looking? The belief about the size of the thing times one curve c(n): how well a chain can hold a thing that covers n tokens, measured on the training pokes
(motion only). Value of a look z: V(z) = sum_l p_l c(n_l(z)). Against: the imagined values, fixed orders, the hand rule "about 200 tokens", random, hindsight.
usage: looks9.py S DEVFILE STAGE2 READINGS [threads]   (CPU; the values of all 15 sets of looks are kept in OUT/table_DEVFILE_STAGE2.pt)"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import HERE, ROOT, BIG
import sys, os, math, json; S, dv, nm, rdg = sys.argv[1:5]; NT = int(sys.argv[5]) if len(sys.argv) > 5 else 10; os.environ['CUDA_VISIBLE_DEVICES'] = ''; sys.path[:0] = [HERE, HERE]; import torch, numpy as np, gh, torch.nn as nn, torch.nn.functional as F; torch.set_num_threads(NT)
def part(f, a, b, ns): t = open(f'{HERE}/{f}.py').read(); exec(t[t.index(a):t.index(b)], ns); return ns
A9 = part('stage9', 'def lam(ks)', 'def balance', dict(nn=nn, torch=torch, math=math, gh=gh, F=F, dev='cpu')); belief = part('engine9', 'def belief(', 'def load_across', dict(torch=torch, np=np, math=math, DOUBT=.1, dev='cpu'))['belief']; OUT = BIG + '/out'; rng = np.random.default_rng(0)
edges = np.exp(np.linspace(0, math.log(1200), 15)); mid = np.sqrt(edges[1:] * edges[:-1])


def curve(f):
    """best IoU on the chain as a function of the tokens the thing covers, mean over all looks of the training pokes; smoothed over neighbouring bins"""
    D = torch.load(f, map_location='cpu', weights_only=False); t, b = D['tok'].float().numpy(), D['iou'].float().amax(2).numpy(); k = np.clip(np.digitize(t, edges) - 1, 0, 13); use = t >= 1; c = np.array([[b[:, l][(k[:, l] == j) & use[:, l]].mean() if ((k[:, l] == j) & use[:, l]).sum() > 30 else np.nan for j in range(14)] for l in range(t.shape[1])]); return np.nanmean(c, 0)


def peak(c): i = int(np.argmax(c)); return np.r_[np.minimum.accumulate(c[:i + 1][::-1])[::-1], np.minimum.accumulate(c[i:])[1:]]                # smaller and larger things are not easier
def c_of(C, n): return np.interp(np.log(np.clip(n, 1, 1199)), np.log(mid), peak(C))


if __name__ == '__main__':
    cf = f'{OUT}/legible_{rdg}.npy'
    if not os.path.exists(cf): np.save(cf, curve(f'{OUT}/{rdg}.pt'))
    C = np.load(cf); print('tokens', mid.round().astype(int).tolist(), '\nbest IoU', (100 * C).round(1).tolist(), flush=True); E = torch.load(f'{OUT}/{dv}.pt', map_location='cpu', weights_only=False); tf = f'{OUT}/table_{dv}_{nm}.pt'; Tb = torch.load(tf, map_location='cpu', weights_only=False) if os.path.exists(tf) else {}
    if len(Tb) < len(E):
        c = torch.load(f'{OUT}/{nm}.pt', map_location='cpu', weights_only=False); A = c['args']
        for st, d in E.items():
            n = len(d['q']); net = A9['Across'](int(A['d']), int(A['layers']), drop=A['drop'], din=d['z'].shape[-1], own=int(A['own']), twoheads=int(A['two']), bel=int(A.get('bel', 0)), imag=int(A.get('imag', 0))); net.load_state_dict(c['sd']); net.eval(); o = torch.zeros(16, n, 4, d['q'].shape[-1], dtype=torch.half)
            with torch.no_grad():
                for m in range(1, 16): seen = torch.tensor([(m >> l) & 1 for l in range(4)], dtype=torch.bool); o[m] = torch.cat([torch.sigmoid(net({k: d[k][a:a + 128].float() for k in ('z', 'q', 'w')}, seen.expand(min(128, n - a), 4), d['ks'], d['zoom'].float())) for a in range(0, n, 128)]).half()
            Tb[st] = o
        torch.save(Tb, tf)
    R = {}
    for st, d in E.items():
        Q = Tb[st].float().numpy(); I = d['iou'][:, :, 0].float().numpy(); n = len(I); g = np.arange(n); zo = d['zoom'].float().numpy(); ks = d['ks'].float().numpy(); K = Q.shape[-1]; seen = np.array([[(m >> l) & 1 for l in range(4)] for m in range(16)], bool); P = np.zeros_like(Q)
        for m in range(1, 16): P[m] = belief(torch.from_numpy(Q[m]), d['ks'])[0].numpy()
        tok = ks[:, None, :] / zo[:, None, None] ** 2 * zo[None, :, None] ** 2; CT = c_of(C, tok)                                                  # CT[l, z, k]: how well look z holds a thing of size ks[l, k] of look l
        def answer(m): v = np.where(seen[m][:, :, None], Q[m, g], -1).reshape(n, -1); b = v.argmax(1); return v.max(1), b // K, b % K
        def score(m): _, l, k = answer(m); return 100 * I[g, l, k].mean()
        def V(m): _, l, k = answer(m); p = P[m, g, l]; return np.einsum('nk,nzk->nz', p, CT[l]) / np.maximum(p.sum(1), 1e-9)[:, None], l
        def VP(m):                                                                                                                                # the beliefs of all looks taken, added
            _, l, k = answer(m); w = seen[m][:, :, None] * P[m, g]; return np.einsum('nlk,lzk->nz', w, CT) / np.maximum(w.sum((1, 2)), 1e-9)[:, None], l
        def rank(nme, m):
            un = ~seen[m]; _, l, k = answer(m)
            if nme.startswith('pooled'): return np.where(un, VP(m)[0], -9)
            if nme.startswith('belief'): return np.where(un, V(m)[0], -9)
            if nme.startswith('imag'): return np.where(un, Q[m, g].max(-1), -9)
            if nme.startswith('order'): o = [float(x) for x in nme[6:].split()]; return np.where(un, -np.array([o.index(z) for z in (1., 1.5, 2., 3.)])[None] * 1., -9)
            if nme.startswith('random'): return np.where(un, rng.random((n, 4)), -9)
            if nme.startswith('about'): return np.where(un, -np.abs(np.log(ks[l, k][:, None] / zo[l][:, None] ** 2 * zo[None] ** 2 / 200.)), -99)
            return np.where(un, np.stack([I[g, answer(m | (1 << j))[1], answer(m | (1 << j))[2]] for j in range(4)], 1), -9)
        r = {}
        for nme in ('belief over size', 'pooled belief', 'imagined values', 'about 200 tokens', 'order 1 3 2 1.5', 'order 1 2 3 1.5', 'order 1 1.5 2 3', 'random', 'hindsight'):
            m = np.ones(n, int); s = [score(m)]
            for _ in range(3): m = m | (1 << rank(nme, m).argmax(1)); s.append(score(m))
            r[nme] = [round(float(x), 1) for x in s]
        for nme, taus in (('belief over size', (-.2, -.1, -.05, -.02, 0., .01, .02, .04, .06)), ('pooled belief', (-.05, -.02, -.01, 0., .01, .02, .04)), ('imagined values', (-.12, -.09, -.06, -.03, 0., .03))):
            o = []
            for t in taus:
                m = np.ones(n, int); act = np.ones(n, bool)
                for _ in range(3):
                    w = rank(nme, m); now = V(m)[0][g, V(m)[1]] if nme.startswith('belief') else VP(m)[0][g, VP(m)[1]] if nme.startswith('pooled') else answer(m)[0]; act &= w.max(1) - now > t; m = np.where(act, m | (1 << w.argmax(1)), m)
                o.append((t, round(float(seen[m].sum(1).mean()), 2), round(float(score(m)), 1)))
            r[nme + ', stop at gain t: (t, looks, IoU)'] = o
        R[st] = r; print(f'== {st} {n}'); [print(f'  {k:60s} {v}', flush=True) for k, v in r.items()]
    json.dump(R, open(f'{OUT}/looks_{nm}.json', 'w'))
