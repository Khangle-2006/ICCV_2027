"""The decision rules of the paper on the twelve masks of the mask decoder (dec_ask.py): means over the seeds that exist and the three development sets, and the differences that matter with 95 % intervals (pictures are drawn again, all seeds together).
usage: decask_sum.py OUT_DIR OUT.json NAME,NAME... [all|first]"""
import sys, os, json, numpy as np; O, out, names = sys.argv[1], sys.argv[2], sys.argv[3].split(','); M = sys.argv[4] if len(sys.argv) > 4 else 'all'; SETS = dict(s='spelke_dev', c='coco_dev', d='davis_train')


def boot(x, g, B=2000):
    """x: objects; g: picture of every object -> mean and interval, in percent"""
    i = np.unique(g, return_inverse=True)[1]; a, b = np.bincount(i, x), np.bincount(i); r = np.random.default_rng(0).integers(len(a), size=(B, len(a))); m = a[r].sum(1) / b[r].sum(1); return [100 * float(x.mean()), *(100 * float(v) for v in np.percentile(m, (2.5, 97.5)))]


have = [n for n in names if all(os.path.exists(f'{O}/decask_{n}_{st}_{M}.npz') for st in SETS.values())]; assert have, 'no seed is complete'; J = dict(seeds=len(have), names=have, masks=M, sets={})
for s, st in SETS.items():
    Z = [np.load(f'{O}/decask_{n}_{st}_{M}.npz') for n in have]; im = Z[0]['im']; assert all(np.array_equal(z['im'], im) for z in Z); m = {k: np.mean([z[k] for z in Z], 0) for k in Z[0].files if k[:2] in ('q_', 'se')}; J['sets'][s] = dict(n=len(im), mean={k: (100 * v.mean(0)).round(2).tolist() for k, v in m.items()}, nest=100 * float(np.mean([z['nest'] for z in Z])),
        diff={**{f'ask-{w}.{q}': boot(m['q_ask'][:, q] - m['q_' + w][:, q], im) for w in ('half', 'random') for q in (1, 2, 3)}, **{f'alt-{w}.{a}': boot(m['set_alt'][:, a - 1] - m['set_' + w][:, a - 1], im) for w in ('overlap', 'top') for a in (2, 4, 8)}})
J['mean'] = {k: np.mean([J['sets'][s]['mean'][k] for s in SETS], 0).round(2).tolist() for k in J['sets']['s']['mean']}
json.dump(J, open(out, 'w'), indent=1); print(len(have), 'seeds', {k: [round(x, 1) for x in v] for k, v in J['mean'].items()}); [print(s, {k: [round(x, 1) for x in v] for k, v in J['sets'][s]['diff'].items()}) for s in SETS]
