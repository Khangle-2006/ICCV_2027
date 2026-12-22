"""The six classical stops of the untrained chain on the three development sets, and LIGH (seed 0) on the same pokes: mean IoU of the one answer (per poke).
usage: classic_dev.py CLASSICDIR PROPDIR OUT.json      -> adds spelke_dev, davis_train, coco_dev and their mean (dev) to OUT (the file of classic_sum.py / classic_more.py)"""
import sys, json, glob, numpy as np
C, P, out = sys.argv[1:4]; R = ('level', 'cond', 'gap', 'lgap', 'otsu', 'lotsu'); d = json.load(open(out))
def load(f):
    z = [np.load(x, allow_pickle=True) for x in sorted(glob.glob(f))]; assert z, f; return {k: np.concatenate([a[k] for a in z]) for k in ('U', 'idx') if k in z[0].files}
for st in ('spelke_dev', 'davis_train', 'coco_dev'):
    e = {'n': None, 'mean': {}, 'diff': {}}
    for r in R + ('ligh',):
        z = load(f'{C}/chain_{st}_{r}_p*.npz' if r != 'ligh' else f'{P}/chain_{st}_final_s0_p*.npz'); u = z['U'].astype(float)
        if 'idx' in z: u = u[np.argsort(z['idx'])]
        e['mean'][r] = [100 * u.mean()]; e['n'] = e['n'] or len(u); assert len(u) == e['n'], (st, r, len(u), e['n'])
    d[st] = e; print(st, e['n'], {r: round(v[0], 1) for r, v in e['mean'].items()})
d['dev'] = {'n': None, 'mean': {r: [sum(d[st]['mean'][r][0] for st in ('spelke_dev', 'davis_train', 'coco_dev')) / 3] for r in R + ('ligh',)}, 'diff': {}}; print('dev', {r: round(v[0], 2) for r, v in d['dev']['mean'].items()})   # mean of the three sets
json.dump(d, open(out, 'w'))
