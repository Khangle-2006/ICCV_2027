"""Two more lines of the table 'what the belief buys', on the masks of other systems (pick9.py, askmask.py), with paired intervals; mean over the systems.
 judge  choice among the masks by the expected IoU under the belief (Eq. 6) minus choice of the mask closest to our own answer (needs no belief)            SAM ViT-B, SAM 2.1 L, UnSAMv2
 askm   IoU after one / three questions about the masks: our belief minus all masks equally likely (the usual start) and minus a belief made from the system's own scores    SAM 2.1 L, UnSAMv2
usage: pays.py DIR OUT.json SEEDS SET..."""
import sys, glob, json, numpy as np; D, out, seeds = sys.argv[1], sys.argv[2], sys.argv[3].split(','); J = {}; B = 4000


def npz(stem, keys):
    F = [np.load(f, allow_pickle=True) for f in sorted(glob.glob(f'{D}/{stem}.npz'))]; assert F, stem; r = {k: np.concatenate([f[k] for f in F]) for k in keys}; o = r['idx'].argsort(kind='stable') if 'idx' in r else np.arange(len(r[keys[0]])); return {k: v[o] for k, v in r.items()}


for st in sys.argv[4:]:
    o = {}
    def boot(d, g, name):
        """d: seeds x pokes (IoU difference)"""
        u, i, c = np.unique(g, return_inverse=True, return_counts=True); G, n = len(u), len(g); w = 1 / c[i] / G if st.startswith(('fbms', 'motion')) else np.full(n, 1 / n); r = np.random.default_rng(0); cnt = np.stack([np.bincount(r.integers(G, size=G), minlength=G) for _ in range(B)]).astype(float); sd = r.integers(len(d), size=(B, len(d))); den = cnt @ np.bincount(i, w, G); ds = cnt @ np.stack([np.bincount(i, w * x, G) for x in d]).T / den[:, None]
        o[name] = [float(100 * (d * w).sum(1).mean()), *(float(v) for v in np.percentile(100 * ds.mean(1), [2.5, 97.5])), *(float(v) for v in np.percentile(100 * np.take_along_axis(ds, sd, 1).mean(1), [2.5, 97.5]))]
    E = []
    for m, K in (('sam_b', 3), ('sam21_l', 3), ('unsamv2', 10)):
        p = npz(f'prop_{st}_{m}_p*', ('idx', 'U', 'group')); g = p['group'].astype(str); d = []
        for s in seeds: v = npz(f'value_{st}_{m}_final_s{s}', ('idx', 'V', 'J')); assert np.array_equal(v['idx'], p['idx']); a = np.arange(len(g)); d.append(p['U'][a, v['V'][:, :K].argmax(1)].astype(float) - p['U'][a, v['J'][:, :K].argmax(1)])
        boot(np.array(d), g, 'judge.' + m); E.append(np.array(d))
    boot(np.mean(E, 0), g, 'judge'); E = {}
    for m in ('sam21_l0', 'unsamv20'):
        for s in seeds:
            z = npz(f'askmask_{st}_{m}_final_s{s}_p*', ('idx', 'group', 'cut', 'flat', 'own', 'half'))
            for k in ('flat', 'own', 'half'):
                for t in (1, 3): E.setdefault((k, t), {}).setdefault(m, []).append(z['cut'][:, t].astype(float) - z[k][:, t])
    h = z['group'].astype(str)
    for (k, t), e in E.items():
        for m, d in e.items(): boot(np.array(d), h, f'askm.{k}{t}.{m[:-1]}')
        boot(np.mean([np.array(d) for d in e.values()], 0), h, f'askm.{k}{t}')
    J[st] = o; f = lambda k: '{:+.1f} [{:+.1f}, {:+.1f}]'.format(*o[k][:3]); print(f'{st:12s} judge {f("judge")} (SAM B {f("judge.sam_b")}, 2.1 {f("judge.sam21_l")}, UnSAMv2 {f("judge.unsamv2")}) | one question about masks: - equal weights {f("askm.flat1")}, - own scores {f("askm.own1")} | three: {f("askm.flat3")}, {f("askm.own3")}')
json.dump(J, open(out, 'w'), indent=1)
