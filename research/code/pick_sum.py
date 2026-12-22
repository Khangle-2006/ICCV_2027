"""Who sets the stop?  Summary of prop2.py (masks of other systems for one click), chain9.py (our belief, the plain answers of the controls) and pick9.py (value of every mask under the belief): all rules on the same masks of the same pokes.
Rules.  own: the mask in which the system itself has most confidence (its predicted IoU) | single: SAM's mask for an unambiguous click | demo: UnSAMv2 at its demo's setting, granularity .2 | fixed: one rule for all images (SAM: the smallest,
middle or largest of its three masks; UnSAMv2: one granularity), the best one IN HINDSIGHT on this very set | belief: the largest expected IoU under our belief | both: expected IoU under our belief times the system's own predicted IoU |
answer: the mask closest to our own plain answer | growth, dec ...: the mask closest to the plain answer of a control | best: the best mask, which needs the truth.
Averages as in our own scoring: over objects; for moving sets first within a group (clip). Parts and wholes of PartImageNet apart. Intervals (95 %): resampling of groups (images or clips), all seeds together.
usage: pick_sum.py DIRS OUT.json SEEDS CONTROLS MODELS SET...        SEEDS final_s0,final_s1   CONTROLS growth=growth,dec=dec_s0+dec_s1 (or -)   MODELS sam_b,sam21_l,unsamv2          env S=scratch folder (official measure of SpelkeBench, clips of DAVIS-345), ADD=1 keeps what OUT.json holds"""
import sys, os, glob, json, numpy as np; DIRS, out = sys.argv[1].split(','), sys.argv[2]; SEEDS = sys.argv[3].split(','); CTRL = {c.split('=')[0]: c.split('=')[1].split('+') for c in sys.argv[4].split(',') if c != '-'}; MODELS = sys.argv[5].split(','); S = os.environ.get('S', ''); J = json.load(open(out)) if os.path.exists(out) and os.environ.get('ADD') else {}


def npz(stem, keys): F = [np.load(f, allow_pickle=True) for f in next((g for g in (sorted(glob.glob(f'{d}/{stem}.npz')) for d in DIRS) if g), [])]; return {k: np.concatenate([f[k] for f in F]) for k in keys} if F else None


def ci(d, w, i, n, B=2000): a, b = np.bincount(i, w * d, n), np.bincount(i, w, n); r = np.random.default_rng(0).integers(n, size=(B, n)); m = a[r].sum(1) / b[r].sum(1); return [float(100 * (w * d).sum()), *(float(x) for x in np.percentile(100 * m, [2.5, 97.5]))]


def official(st, stem, choice):
    """AR and mIoU of the benchmark's own programme for every rule (name -> column of every poke), per image, from the masks at full size that prop2.py kept"""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import official as of; f = npz(stem, ('idx', 'F', 'im')); o = f['idx'].argsort(); F, im = f['F'][o], f['im'][o]; G = [d[2] for d in of.load(S, dict(spelke_all='all', spelke_offdev='dev')[st])]; R = {a: np.zeros((len(G), 2)) for a in choice}
    for g in range(len(G)):
        i = np.flatnonzero(im == g); assert len(i) == len(G[g]), (g, len(i), len(G[g])); X = np.unpackbits(F[i], axis=-1).astype(bool); memo = {}
        for a, c in choice.items():
            k = tuple(c[i])
            if k not in memo: memo[k] = of.scores(X[np.arange(len(i)), c[i]], G[g])[0][:2]
            R[a][g] = memo[k]
    return R


def rules(U, Q, A, val, o, K, fam):
    """-> name -> list of columns per seed (one list entry for rules without seeds); the columns o .. o + K - 1 are the masks among which is chosen"""
    k = slice(o, o + K); n = len(U); top = lambda x: o + x.argmax(1); one = lambda c: np.full(n, c); R = {}
    if fam == 'sam': rk = A[:, k].argsort(1, kind='stable'); R.update(own=[top(Q[:, k])], single=[one(3)], smallest=[rk[:, 0]], middle=[rk[:, 1]], largest=[rk[:, 2]]); fixed = ('smallest', 'middle', 'largest')
    else: R.update(own=[top(Q[:, k])], demo=[one(o + 1)], **{f'g{(g + 1) / 10:.1f}': [one(o + g)] for g in range(10)}); fixed = tuple(f'g{(g + 1) / 10:.1f}' for g in range(10))
    R['best'] = [top(U[:, k])]; s = [val[t] for t in SEEDS if t in val]
    if s: R.update(belief=[top(v['V'][:, k]) for v in s], both=[top(v['V'][:, k] * Q[:, k].clip(0, 1)) for v in s], answer=[top(v['J'][:, k]) for v in s])
    for c, tags in CTRL.items():
        v = [val[t] for t in tags if t in val]
        if v: R[c] = [top(x['J'][:, k]) for x in v]
    return R, fixed


for st in sys.argv[6:]:
    for model in MODELS:
        p = npz(f'prop_{st}_{model}_p*', ('idx', 'U', 'Q', 'A', 'group'))
        if p is None: continue
        o = p['idx'].argsort(); p = {k: v[o] for k, v in p.items()}; val = {}; grp = p['group'].astype(str)
        for t in dict.fromkeys(SEEDS + sum(CTRL.values(), [])):
            v = npz(f'value_{st}_{model}_{t}', ('idx', 'V', 'J', 'W'))
            if v is not None: q = v['idx'].argsort(); assert np.array_equal(v['idx'][q], p['idx']), (st, model, t); val[t] = {a: v[a][q] for a in 'VJW'}
        if st == 'davis345' and S: grp = np.load(S + '/r5/rev/evalcode/davis345_match.npz')['clip'].astype(str); assert len(grp) == len(p['idx']) == 345 and np.array_equal(p['idx'], np.arange(345))
        for kind in (('part', 'whole') if st.startswith('pin_') else ('',)):
            s_ = np.array([g.startswith(kind) for g in grp]); U, Q, A = (p[k][s_].astype(float) for k in 'UQA'); vl = {t: {a: x[s_] for a, x in v.items()} for t, v in val.items()}; g = np.array([q.split('/')[-1] if kind else q for q in grp[s_]]); n = len(U); k = np.arange(n); u, gi, c = np.unique(g, return_inverse=True, return_counts=True); ng = len(u); w = 1 / c[gi] / ng if st.startswith(('fbms', 'motion')) else np.full(n, 1 / n)
            for fam, a0, K in ((('sam', 0, 3),) if U.shape[1] == 4 else (('first', 0, 10), ('refined', 10, 10))):
                R, fixed = rules(U, Q, A, vl, a0, K, fam); iou = {a: np.mean([U[k, c_] for c_ in cs], 0) for a, cs in R.items()}; mean = {a: float(100 * (w * v).sum()) for a, v in iou.items()}; top = max(fixed, key=mean.get); mean['fixed'], iou['fixed'] = mean[top], iou[top]; seeds = {a: [float(100 * (w * U[k, c_]).sum()) for c_ in cs] for a, cs in R.items() if len(cs) > 1 or a in ('belief', 'both', 'answer')}
                e = dict(n=n, groups=ng, fixed=top, mean=mean, seeds=seeds, diff={}); key = f'{st}{"." + kind if kind else ""}|{model}{"" if fam == "sam" else ":" + fam}'
                for lead in ('belief', 'both'):
                    if lead in iou: e['diff'][lead] = {a: ci(iou[lead] - iou[a], w, gi, ng) for a in ('own', 'fixed', 'single', 'demo', 'answer', 'best', *CTRL, *(('belief',) if lead == 'both' else ())) if a in iou}
                if st in ('spelke_all', 'spelke_offdev'):
                    ch = {f'{a}#{i}': c_ for a, cs in R.items() for i, c_ in enumerate(cs)}; O = official(st, f'prop_{st}_{model}_p*', ch); O = {a: np.mean([O[f'{a}#{i}'] for i in range(len(cs))], 0) for a, cs in R.items()}; tp = {m: max(fixed, key=lambda a: O[a][:, m].mean()) for m in (0, 1)}; fx = np.stack([O[tp[m]][:, m] for m in (0, 1)], 1); O['fixed'] = fx; r = np.random.default_rng(0).integers(len(fx), size=(2000, len(fx))); e['official'] = {a: [float(x) for x in 100 * v.mean(0)] for a, v in O.items()}; e['official_fixed'] = [tp[0], tp[1]]; e['official_diff'] = {}
                    for lead in ('belief', 'both'):
                        if lead in O: e['official_diff'][lead] = {a: [[float(100 * d[:, m].mean()), *(float(x) for x in np.percentile(100 * d[:, m][r].mean(1), [2.5, 97.5]))] for m in (0, 1)] for a in ('own', 'fixed', 'single', 'demo', 'answer', 'best', *CTRL) if a in O for d in (O[lead] - O[a],)}
                J[key] = e; f = lambda a: f'{a} {mean[a]:.1f}' if a in mean else ''
                print(f'{key:30s} n {n:5d}/{ng:4d} | ' + ' '.join(f(a) for a in ('own', 'single', 'demo', *fixed) if a in mean) + f' | best {mean["best"]:.1f} | fixed = {top}' + (f' || BELIEF {mean["belief"]:.1f} (' + ' '.join(f'{x:.1f}' for x in seeds['belief']) + f') both {mean["both"]:.1f} answer {mean["answer"]:.1f}' if 'belief' in mean else '') + ''.join(f' {c} {mean[c]:.1f}' for c in CTRL if c in mean))
                for lead in e['diff']: print(' ' * 24 + f'{lead:7s}' + ' | '.join(f'- {a} {v[0]:+.1f} [{v[1]:+.1f}, {v[2]:+.1f}]' for a, v in e['diff'][lead].items()))
                if 'official' in e: print(' ' * 24 + 'official AR/mIoU: ' + ' | '.join(f'{a} {v[0]:.1f}/{v[1]:.1f}' for a, v in e['official'].items() if a[0] != 'g' or a == 'growth') + f' | fixed = {tp[0]}, {tp[1]}'); [print(' ' * 24 + f'{lead} official: ' + ' | '.join(f'- {a} {v[0][0]:+.1f} [{v[0][1]:+.1f}, {v[0][2]:+.1f}] / {v[1][0]:+.1f} [{v[1][1]:+.1f}, {v[1][2]:+.1f}]' for a, v in e['official_diff'][lead].items())) for lead in e['official_diff']]
json.dump(J, open(out, 'w'), indent=1)
