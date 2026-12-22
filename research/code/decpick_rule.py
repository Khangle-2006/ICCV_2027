"""The mask decoder draws, LIGH stops: the rule of PREREG (21/12/2026, 00:32), scored once on the four test sets.   decpick_rule.py DIR SEEDS SET ...   (writes DIR/decpick_SEEDS.json, copied to out/decpick.json for the tables)
Per set: the decoder's own choice (its predicted IoU Q), the choice by V (expected IoU under our belief), by V times Q, the nearest mask to our answer, our own answer, the best of the twelve; mean over the pokes (over the clips first for fbms and motion),
differences with 95 % intervals from 2,000 bootstrap samples of images or clips (DAVIS-345: of clips, as everywhere in the paper); last line: the mean of the sets. Seeds: averaged per poke. Also how often the decoder's choice is smaller / larger than the truth's best mask."""
import sys, glob, json, numpy as np
S = sys.argv.pop(1); R, seeds, sets = sys.argv[1], sys.argv[2].split(','), sys.argv[3:]; MATCH = S + '/r5/rev/evalcode/davis345_match.npz'
def npz(stem):
    f = sorted(glob.glob(f'{R}/{stem}.npz')); assert f, stem; z = [np.load(x, allow_pickle=True) for x in f]; return {k: np.concatenate([a[k] for a in z]) for k in z[0].files if z[0][k].ndim}
rng, B, boot, out = np.random.default_rng(0), 2000, {}, {}
for st in sets:
    acc = {}
    for s in seeds:
        P, C, V = npz(f'prop_{st}_dec_s{s}_p*'), npz(f'chain_{st}_final_s{s}_p*'), npz(f'value_{st}_dec_s{s}_final_s{s}')
        o = P['idx'].argsort(); ix = P['idx'][o]; q = C['idx'].argsort(); q = q[np.searchsorted(C['idx'][q], ix)]; w = V['idx'].argsort(); w = w[np.searchsorted(V['idx'][w], ix)]; assert np.array_equal(C['idx'][q], ix) and np.array_equal(V['idx'][w], ix)
        U, Q, A, g = P['U'][o], P['Q'][o], P['A'][o], P['group'][o].astype(str); g = np.load(MATCH)['clip'].astype(str)[ix] if st == 'davis345' else g; k = np.arange(len(U)); Vv, J = V['V'][w], V['J'][w]; c = dict(own=Q.argmax(1), V=Vv.argmax(1), VQ=(Vv * Q).argmax(1), near=J.argmax(1), best=U.argmax(1))
        for a, i in c.items(): acc.setdefault(a, []).append(U[k, i])
        acc.setdefault('ours', []).append(C['U'][q].astype(float)); acc.setdefault('small_own', []).append((A[k, c['own']] < .8 * A[k, c['best']]).astype(float)); acc.setdefault('large_own', []).append((A[k, c['own']] > 1.25 * A[k, c['best']]).astype(float)); acc.setdefault('small_V', []).append((A[k, c['V']] < .8 * A[k, c['best']]).astype(float)); acc.setdefault('large_V', []).append((A[k, c['V']] > 1.25 * A[k, c['best']]).astype(float))
    u = {a: 100 * np.mean(v, 0) for a, v in acc.items()}; g_, i, c = np.unique(g, return_inverse=True, return_counts=True); clip = st.startswith(('fbms', 'motion')); n = len(g_); r = rng.integers(n, size=(B, n)); wt = np.ones(n) if clip else c.astype(float)
    per = {a: np.bincount(i, v) / c for a, v in u.items()}; mean = {a: float((v * wt).sum() / wt.sum()) for a, v in per.items()}; bs = {a: (v[r] * wt[r]).sum(1) / wt[r].sum(1) for a, v in per.items()}; out[st] = dict(n=len(g), mean=mean, diff={})
    for a, b in (('V', 'own'), ('VQ', 'own'), ('V', 'ours'), ('VQ', 'ours'), ('own', 'ours')): d = bs[a] - bs[b]; boot.setdefault(f'{a}-{b}', []).append(d); out[st]['diff'][f'{a}-{b}'] = [mean[a] - mean[b], float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
    print(f'{st:12s} n {len(g)}', ' '.join(f'{a} {v:.1f}' for a, v in mean.items()), '|', ' | '.join(f'{k} {v[0]:+.1f} [{v[1]:+.1f}, {v[2]:+.1f}]' for k, v in out[st]['diff'].items()))
m = {a: float(np.mean([out[s]['mean'][a] for s in sets])) for a in out[sets[0]]['mean']}; D = {k: [float(np.mean([out[s]['diff'][k][0] for s in sets])), float(np.percentile(np.mean(v, 0), 2.5)), float(np.percentile(np.mean(v, 0), 97.5))] for k, v in boot.items()}; out['all'] = dict(mean=m, diff=D, sets=sets, seeds=seeds)
print(f'MEAN of {len(sets)}', ' '.join(f'{a} {v:.1f}' for a, v in m.items()), '|', ' | '.join(f'{k} {v[0]:+.1f} [{v[1]:+.1f}, {v[2]:+.1f}]' for k, v in D.items())); json.dump(out, open(f'{R}/decpick_{"".join(seeds)}.json', 'w'), indent=1)
