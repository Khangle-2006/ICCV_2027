"""Summary of buys.py: what each decision gains by the belief over the simplest rule without one, with paired 95 % intervals.
usage: buys_sum.py DIR OUT.json SEEDS SET...          DIR/{SET}_s{SEED}.npz
Means over pokes; for videos (fbms, motion) over clips first. Two intervals per difference: 'ci' draws images (clips) again, seeds averaged; 'cis' draws seeds and images."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import HERE, ROOT, BIG
import sys, json, os, numpy as np; D, out, seeds = sys.argv[1], sys.argv[2], sys.argv[3].split(','); J = {}; B = 4000; HERE = os.path.dirname(os.path.abspath(__file__))
DIFF = {'first-likely': ('first', 'likely'), 'first-half': ('first', 'half'), 'gain-free2': ('gain2', 'free2'), 'gain-free4': ('gain4', 'free4'), 'gain-free8': ('gain8', 'free8')}
for n in (1, 3): DIFF |= {f'ask-bisect{n}': (f'value-belief{n}', f'bisect-left{n}'), f'ask-bisectown{n}': (f'value-belief{n}', f'bisect-own{n}'), f'ask-mid{n}': (f'value-belief{n}', f'mid-belief{n}'), f'ask-random{n}': (f'value-belief{n}', f'random-belief{n}'), f'read{n}': (f'value-belief{n}', f'value-left{n}'), f'point{n}': (f'value-left{n}', f'bisect-left{n}'), f'midleft{n}': (f'value-left{n}', f'mid-left{n}')}
for st in sys.argv[4:]:
    Z = [np.load(f'{D}/{st}_s{s}.npz', allow_pickle=True) for s in seeds if os.path.exists(f'{D}/{st}_s{s}.npz')]
    if not Z: continue
    W = [str(w) for w in Z[0]['ways']]; g = Z[0]['group'].astype(str)
    if st == 'davis345' and os.environ.get('DAVISCLIP'): g = np.load(os.environ['DAVISCLIP'])['clip'].astype(str)
    if st == 'pin2_val': g = Z[0]['im'].astype(str)
    u, i, c = np.unique(g, return_inverse=True, return_counts=True); n = len(g); w = 1 / c[i] / len(u) if st.startswith(('fbms', 'motion')) else np.full(n, 1 / n); X = {}
    for z in Z: assert np.array_equal(z['idx'], Z[0]['idx'])
    for k, name in enumerate(('first', 'likely', 'half')): X[name] = np.stack([z['first'][:, k] for z in Z])
    for k, name in enumerate(('gain', 'free')):
        for m in (2, 4, 8): X[f'{name}{m}'] = np.stack([z['more'][:, k, m - 1] for z in Z])
    for k, name in enumerate(W):
        for t in range(4): X[f'{name}{t}'] = np.stack([z['ask'][:, k, t] for z in Z])
    X['promised'] = np.stack([z['prom'][:, 1] - z['prom'][:, 0] for z in Z]); X['obtained'] = X['value-belief1'] - X['value-belief0']
    G, S_, r = len(u), len(Z), np.random.default_rng(0); pick = r.integers(G, size=(B, G)); sd = r.integers(S_, size=(B, S_)); bw = np.bincount(i, w, G); per = lambda x: np.stack([np.bincount(i, w * q, G) for q in x]); o = dict(n=n, groups=G, seeds=S_, mean={k: float(100 * (v * w).sum(1).mean()) for k, v in X.items()}, by_seed={k: [float(100 * t) for t in (v * w).sum(1)] for k, v in X.items()}, diff={})
    cnt = np.stack([np.bincount(p, minlength=G) for p in pick]).astype(float); den = cnt @ bw
    for k, (a, b) in DIFF.items():
        d = per(X[a] - X[b]); ds = (cnt @ d.T) / den[:, None]; ci = np.percentile(100 * ds.mean(1), [2.5, 97.5]); cis = np.percentile(100 * np.take_along_axis(ds, sd, 1).mean(1), [2.5, 97.5]); o['diff'][k] = [float(100 * d.sum(1).mean()), *map(float, ci), *map(float, cis)]
    J[st] = o; f = lambda k: '{:+.1f} [{:+.1f}, {:+.1f}]'.format(*o['diff'][k][:3]); m = o['mean']
    print(f"{st:12s} n {n} groups {G} seeds {S_} | first {m['first']:.1f}, most probable {f('first-likely')}, above half {f('first-half')}\n   best of 4: {m['gain4']:.1f} - {m['free4']:.1f} = {f('gain-free4')} | of 2 {f('gain-free2')} | of 8 {f('gain-free8')}")
    for t in (1, 3): print(f"   {t} question(s): ours {m[f'value-belief{t}']:.1f}, bisect {m[f'bisect-left{t}']:.1f}: {f(f'ask-bisect{t}')} | halving the belief {m[f'mid-belief{t}']:.1f}: {f(f'ask-mid{t}')} | random {f(f'ask-random{t}')} | reading by the largest value left {m[f'value-left{t}']:.1f}: {f(f'read{t}')} | only the point {f(f'point{t}')}")
    print(f"   first question promised {m['promised']:.1f} obtained {m['obtained']:.1f}")
json.dump(J, open(out, 'w'), indent=1)
