"""Who sets the stop on DAVIS-345, split into the 137 frames whose clips this version was not developed on and the 208 others.  Same masks, same choices and same rules as pick_sum.py; only the averaging is restricted.
usage: pick137.py SEALED_PICK_DIR SCRATCH OUT.json"""
import sys, glob, json, numpy as np
D, S, out = sys.argv[1:4]; z = np.load(S + '/r5/rev/evalcode/davis345_match.npz', allow_pickle=True); clip = z['clip'].astype(str)
npz = lambda stem, keys: (lambda F: {k: np.concatenate([f[k] for f in F]) for k in keys})([np.load(f, allow_pickle=True) for f in sorted(glob.glob(f'{D}/{stem}.npz'))])


def ci(d, g, B=2000):
    _, i = np.unique(g, return_inverse=True); n = i.max() + 1; a, b = np.bincount(i, d, n), np.bincount(i, minlength=n); r = np.random.default_rng(0).integers(n, size=(B, n)); m = a[r].sum(1) / b[r].sum(1); return [float(100 * d.mean()), *(float(100 * x) for x in np.percentile(m, [2.5, 97.5]))]


def main():
    J = {}; new = NEW()
    for part, keep in (('all', new | True), ('new', new), ('old', ~new)):
        for model in ('sam_b', 'sam21_l', 'unsamv2'):
            p = npz(f'prop_davis345_{model}_p*', ('idx', 'U', 'Q', 'A')); o = p['idx'].argsort(); p = {k: v[o].astype(float) for k, v in p.items()}; K = 3 if p['U'].shape[1] == 4 else 10; U, Q, A = (p[k][:, :K] for k in 'UQA'); n = np.arange(len(U)); V = []
            for s in range(3): v = npz(f'value_davis345_{model}_final_s{s}', ('idx', 'V')); V.append(v['V'][v['idx'].argsort()][:, :K])
            fixed = {f'rank{k}': U[n, A.argsort(1, kind='stable')[:, k]] for k in range(3)} if K == 3 else {f'g{k + 1}': U[:, k] for k in range(10)}; top = max(fixed, key=lambda a: fixed[a][keep].mean())
            R = dict(own=U[n, Q.argmax(1)], fixed=fixed[top], belief=np.mean([U[n, v.argmax(1)] for v in V], 0), both=np.mean([U[n, (v * Q.clip(0, 1)).argmax(1)] for v in V], 0), best=U.max(1))
            J[f'{part}|{model}'] = dict(n=int(keep.sum()), clips=len(set(clip[keep])), top=top, mean={a: float(100 * v[keep].mean()) for a, v in R.items()}, diff={a: ci((R['belief'] - R[a])[keep], clip[keep]) for a in ('own', 'fixed')})
            print(part, model, {a: round(v, 1) for a, v in J[f'{part}|{model}']['mean'].items()}, top, {a: [round(x, 1) for x in v] for a, v in J[f'{part}|{model}']['diff'].items()}, J[f'{part}|{model}']['n'], J[f'{part}|{model}']['clips'])
    json.dump(J, open(out, 'w'), indent=1)


NEW = lambda: ~z['train'].astype(bool)                       # clips that no development set uses: 137 frames
if __name__ == '__main__': main()
