"""Ways to turn the same growth chain and the same predicted values into one region. Reads the dev readings kept by stage9.py (KEEP=1); the belief is the one of the final system (engine9.belief).
usage: decide.py S OUT.json dev_file.pt [dev_file.pt ...]   -> one look (zoom 1), mean over the files"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import HERE, ROOT, BIG
import sys, json, os; S = sys.argv[1]; sys.path.insert(0, HERE); import numpy as np, torch; torch.set_num_threads(4); torch.cuda.is_available = lambda: False
_t = open(HERE + '/engine9.py').read(); _n = dict(torch=torch, np=np, math=__import__('math')); exec(_t[_t.index('def belief('):_t.index('def legible(')], _n)      # only this function: the engine itself wants a GPU


def belief(q, ks):
    """value curve -> probabilities of the stops, read off the concave hull; normalised. q: n x K (0..1)"""
    w = _n['belief'](torch.as_tensor(q)[:, None], torch.as_tensor(ks)[None].expand(1, -1))[0][:, 0].numpy().astype(float); return w / w.sum(1, keepdims=True).clip(1e-9)


def pick(v): return v.argmax(1)


def rules(q, ks, R=None):
    """q: n x K values in 0..1 -> dict of chosen stops"""
    w = belief(q, ks); tail = w[:, ::-1].cumsum(1)[:, ::-1]; o = {'argmax value (ours)': pick(q), 'most probable stop': pick(w)}                      # tail_k = P(T at least as large as stop k) = probability of the tokens of shell k
    for c in (.3, .5, .7): o[f'average map > {c}'] = np.maximum((tail > c).sum(1) - 1, 0)
    s = ks.astype(float); sh = np.diff(np.concatenate([[0], s])); I = (tail * sh).cumsum(1); tot = I[:, -1:]; o['RankIoU on the average map'] = pick(I / (s + tot - I)); o['RankDice on the average map'] = pick(2 * I / (s + tot)); N = s[-1]                                  # plug-in, independent tokens
    m = I / s; mu = tot / N; om = s / N; b = om * (1 - om) * (m - (tot - I) / np.maximum(N - s, 1)) ** 2; o['Otsu on the average map'] = pick(b[:, :-1]); return o


if __name__ == '__main__':
    T = {}
    for f in sys.argv[3:]:
        D = torch.load(f, map_location='cpu', weights_only=False)
        for st, d in D.items():
            ks = d['ks'].numpy(); I = d['iou'].numpy()[:, :, 0]; q = torch.sigmoid(d['q'].float()).numpy(); g = np.arange(len(q)); r = rules(q[:, 0], ks[0])
            for k, v in r.items(): T.setdefault(k, {}).setdefault(st, []).append(I[g, 0, v].mean())
            c = np.bincount(I[:, 0].argmax(1), minlength=len(ks[0])); fx = I[:, 0].mean(0).argmax(); T.setdefault('one fixed size (chosen on this set)', {}).setdefault(st, []).append(I[:, 0, fx].mean()); T.setdefault('best stop (oracle)', {}).setdefault(st, []).append(I[:, 0].max(1).mean())
    st = list(next(iter(T.values()))); print(f'{"one look, zoom 1":38s}', *[f'{s:>12s}' for s in st])
    for k, v in T.items(): print(f'{k:38s}', *[f'{100 * np.mean(v[s]):12.1f}' for s in st])
    json.dump({k: {s: float(100 * np.mean(v[s])) for s in st} for k, v in T.items()}, open(sys.argv[2], 'w'), indent=1)
