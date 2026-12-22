"""Our stop over many seeds as the chooser of another system's masks (PREREG 21/12/2026 00:47, item 1): from the per-poke files of pick_combo.py (run with EXPO, the frozen exponents).
For every system and set: ours alone (V, eq. judge) minus the system's own choice, and V Q^a A^g (eq. third) minus Q A^g; per seed, mean, deviation, range, and a 95 % interval that resamples
seeds and groups together (4,000 draws; groups: images, clips for FBMS, held-out motion and DAVIS-345). SpelkeBench: official mIoU per image; others: IoU, clips weighted equally on FBMS and held-out motion.
usage: seeds10_combo.py DIR OUT.json MODELS SETS"""
import sys, json, numpy as np
d, out = sys.argv[1:3]; MODELS, SETS = sys.argv[3].split(','), sys.argv[4].split(','); PAIRS = (('ours alone', 'own'), ('ours combined', 'cheap')); J = {}; rng = np.random.default_rng(0); B = 4000
for m in MODELS:
    for st in SETS:
        z = np.load(f'{d}/combo_{m}_{st}.npz', allow_pickle=True); e = J.setdefault(f'{m}|{st}', {})
        for a, b in PAIRS:
            if f'O {a}' in z.files:                                                                   # SpelkeBench: images, official mIoU
                P = 100 * (z[f'O {a}'][:, :, 1] - z[f'O {b}'][:1, :, 1]); Q = np.ones(P.shape[1])
            else:
                g = z['group'].astype(str); u, i = np.unique(g, return_inverse=True); w = z['w'].astype(float); D = 100 * (z[f'U {a}'].astype(float) - z[f'U {b}'][:1].astype(float))
                P = np.stack([np.bincount(i, w * x, len(u)) for x in D]); Q = np.bincount(i, w, len(u))
            per = P.sum(1) / Q.sum(); S, G = P.shape; rs, rg = rng.integers(S, size=(B, S)), rng.integers(G, size=(B, G))
            bs = np.array([(P[rs[t]][:, rg[t]].sum(1) / Q[rg[t]].sum()).mean() for t in range(B)])
            e[f'{a} - {b}'] = dict(per_seed=per.tolist(), mean=float(per.mean()), sd=float(per.std(ddof=1)) if S > 1 else 0., min=float(per.min()), max=float(per.max()), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)), positive=int((per > 0).sum()), seeds=S)
for a, b in PAIRS:
    k = f'{a} - {b}'; v = [e[k] for c, e in J.items() if c != 'all']; J.setdefault('all', {})[k] = dict(mean=float(np.mean([x['mean'] for x in v])), cells=len(v), clear=sum(x['lo'] > 0 for x in v), harm=sum(x['hi'] < 0 for x in v), all_seeds_positive=sum(x['positive'] == x['seeds'] for x in v), min_seed=float(min(x['min'] for x in v)))
json.dump(J, open(out, 'w'), indent=1)
for key, e in J.items():
    print(f'{key:24s}', ' | '.join(f"{k}: {x['mean']:+.1f}" + (f" sd {x['sd']:.1f} [{x['lo']:+.1f}, {x['hi']:+.1f}] seeds>0 {x['positive']}/{x['seeds']}" if 'sd' in x else f" cells {x['cells']} clear {x['clear']} harm {x['harm']} all seeds >0 in {x['all_seeds_positive']}, lowest seed {x['min_seed']:+.1f}") for k, x in e.items()))
