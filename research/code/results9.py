"""Sealed result files -> small CSV tables, one line per object and training seed, so that every number of the paper can be recomputed.
usage: results9.py S OUTDIR      (only sets whose scoring is complete, as the log of seal.py says)"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import HERE, ROOT, BIG
import sys, os, re, glob, csv, numpy as np; S, OUT = sys.argv[1:3]; BIG = BIG; SEALED, L = BIG + '/sealed', BIG + '/log'; os.makedirs(OUT, exist_ok=True); DONE = {}; NAME = {'final': 'ligh', 'dec': 'decoder', 'rule': 'untrained', 'sam': 'sam_vit_b'}
for q in glob.glob(L + '/seal_*.txt'): DONE.update({f'{a}_{b}': int(n) for a, b, m, n in re.findall(r'^\S+ \S+ (\S+) (\S+): done, (\d+) of (\d+) parts', open(q).read(), re.M) if m == n})
split = np.load(f'{S}/r5/spelke_split.npz'); dev = set(split['key'][split['dev']].tolist()); F, count = {}, {}


def table(name, head):
    if name not in F: F[name] = open(f'{OUT}/{name}.csv', 'w', newline=''); csv.writer(F[name]).writerow(head); count[name] = 0
    return csv.writer(F[name])


def put(name, head, rows):
    w = table(name, head); rows = list(rows); w.writerows(rows); count[name] += len(rows)


num = lambda v: [f'{x:.4f}' for x in v]
for run, n in sorted(DONE.items()):
    m = re.match(r'(off_all|one|noc|ask)_?(.*?)_?(final|dec)_s(\d)(?:_mid)?$', run) or re.match(r'(off_all|one|noc|ask)_?(.*?)_?(rule)()$', run) or re.match(r'(off_all|one|noc)_?(.*?)_?(sam)_b()$', run)
    if not m: continue
    kind, st, sy, seed = m.groups(); sy = NAME[sy]; Z = [np.load(f'{SEALED}/{run}_p{i}.npz', allow_pickle=True) for i in range(n)]
    for i, z in enumerate(Z):
        if kind == 'off_all':
            key = z['key'].tolist(); put('spelkebench_images', ['image', 'developed on', 'system', 'seed', 'AR', 'mIoU', 'mIoU one to one', 'IoU own segment', 'AR own segment'], ([k, int(k in dev), sy, seed] + num(a) for k, a in zip(key, z['A'])))
            im = z['im']; o = np.concatenate([np.arange((im == j).sum()) for j in range(len(key))]); put('spelkebench_pokes', ['image', 'segment', 'system', 'seed', 'IoU own segment', 'predicted'], ([key[a], b, sy, seed] + num((c, d)) for a, b, c, d in zip(im, o, z['strict'], z['value'])))
        elif kind == 'one': R = z['R']; put('oneclick_' + st, ['object', 'group', 'system', 'seed', 'tokens', 'first answer'] + [f'best of {j}' for j in range(2, R.shape[1] - 1)] + ['predicted'], ([j, g, sy, seed] + num(r) for j, g, r in zip(z['js'], z['group'], R)))
        elif kind == 'noc': c = z['c']; put('clicks_' + st, ['object', 'name', 'system', 'seed'] + [f'{j + 1}' for j in range(c.shape[1])], ([i + n * j, g, sy, seed] + num(r) for j, (g, r) in enumerate(zip(z['name'], c))))
        elif kind == 'ask':
            for way in ('cut', 'half', 'mid', 'random', 'set', 'user'):
                if way in z.files: put('questions_' + st, ['object', 'group', 'system', 'seed', 'way', '0', '1', '2', '3'], ([j, g, sy, seed, {'cut': 'expected IoU', 'half': 'halving, innermost of tied rings', 'mid': 'halving, middle of tied rings', 'set': 'best of 2^n answers', 'user': 'user who sees the error'}.get(way, way)] + num(r[:4]) for j, g, r in zip(z['idx'], z['group'], z[way])))
PK = SEALED + '/pick'; cat = lambda stem, keys: (lambda Z: {k: np.concatenate([z[k] for z in Z]) for k in keys})([np.load(f, allow_pickle=True) for f in sorted(glob.glob(f'{PK}/{stem}.npz'))]); n3 = lambda v: [f'{x:.3f}' for x in v]
WHO = ['untrained growth', 'untrained growth, Otsu', 'decoder 0', 'decoder 1', 'decoder 2', 'ligh 0', 'ligh 1', 'ligh 2']; TG = ['growth', 'otsu', 'dec_s0', 'dec_s1', 'dec_s2', 'final_s0', 'final_s1', 'final_s2']
for f in sorted({re.sub(r'_p\d+\.npz$', '', os.path.basename(f)) for f in glob.glob(PK + '/prop_*_p*.npz')} - {re.sub(r'_p\d+\.npz$', '', os.path.basename(f)) for f in glob.glob(PK + '/prop_*_dec_s*_p*.npz')}):   # who sets the stop: true IoU of the mask that every rule takes, one line per poke and system (rules as in pick_sum.py)
    st, md = re.match(r'prop_(.*?)_(sam_b|sam21_l|sam21_bp|unsamv2p|unsamv2)$', f).groups(); p = cat(f + '_p*', ('idx', 'U', 'Q', 'A', 'group')); o = p['idx'].argsort(); p = {k: v[o] for k, v in p.items()}; i, val = np.arange(len(o)), {}
    for t in TG: v = cat(f'value_{st}_{md}_{t}', ('idx', 'V', 'J')); q = v['idx'].argsort(); assert np.array_equal(v['idx'][q], p['idx']), (f, t); val[t] = {k: v[k][q] for k in 'VJ'}
    for stage, a0, K in ((('', 0, 3),) if p['U'].shape[1] == 4 else (('first', 0, 10), ('refined', 10, 10))):
        s = slice(a0, a0 + K); U, Q, A = (p[k][:, s].astype(float) for k in 'UQA'); rk = A.argsort(1, kind='stable'); fx = {'single mask': p['U'][:, 3], 'smallest': U[i, rk[:, 0]], 'middle': U[i, rk[:, 1]], 'largest': U[i, rk[:, 2]]} if K == 3 else {f'granularity {(g + 1) / 10:.1f}': U[:, g] for g in range(10)}
        C = {'own confidence': U[i, Q.argmax(1)], **fx, **{w: U[i, val[t]['VJ'[w[0] != 'l']][:, s].argmax(1)] for w, t in zip(WHO, TG)}, **{f'ligh x own {k}': U[i, (val[f'final_s{k}']['V'][:, s] * Q.clip(0, 1)).argmax(1)] for k in range(3)}, 'best': U.max(1)}; X = np.stack(list(C.values()), 1)
        put(f'stop_{st}_{"three" if K == 3 else "ten"}_masks', ['object', 'group', 'system'] + ['stage'] * (K == 10) + list(C), ([j, g, md] + [stage] * (K == 10) + n3(x) for j, g, x in zip(p['idx'], p['group'], X)))
for f in sorted({re.sub(r'_p\d+\.npz$', '', os.path.basename(f)) for f in glob.glob(PK + '/prop_*_dec_s*_p*.npz')}):                  # the mask decoder draws (twelve masks: four looks, three each), LIGH of the same seed picks (rules as in decpick_rule.py)
    st, k = re.match(r'prop_(.*?)_dec_s(\d)$', f).groups(); p = cat(f + '_p*', ('idx', 'U', 'Q', 'group')); o = p['idx'].argsort(); p = {a: v[o] for a, v in p.items()}; v = cat(f'value_{st}_dec_s{k}_final_s{k}', ('idx', 'V', 'J')); q = v['idx'].argsort(); assert np.array_equal(v['idx'][q], p['idx']), f
    U, Q, V, J = (x.astype(float) for x in (p['U'], p['Q'], v['V'][q], v['J'][q])); i = np.arange(len(U)); C = {'own confidence': U[i, Q.argmax(1)], 'ligh': U[i, V.argmax(1)], 'ligh x own': U[i, (V * Q).argmax(1)], 'nearest to the ligh answer': U[i, J.argmax(1)], 'best of twelve': U.max(1)}; X = np.stack(list(C.values()), 1)
    put(f'decoder_masks_{st}', ['object', 'group', 'seed'] + list(C), ([j, g, k] + n3(x) for j, g, x in zip(p['idx'], p['group'], X)))
for f in sorted({re.sub(r'0_final_s\d_p\d+\.npz$', '', os.path.basename(f)) for f in glob.glob(PK + '/askmask_*_p*.npz')}):                  # questions about the masks of another system, mean of the three training seeds
    st, md = re.match(r'askmask_(.*?)_(sam21_l|unsamv2)$', f).groups(); Z = [cat(f'{f}0_final_s{k}_p*', ('idx', 'group', 'cut', 'half', 'random', 'own', 'flat', 'set')) for k in range(3)]; Z = [{k: v[z['idx'].argsort()] for k, v in z.items()} for z in Z]
    for way, nm in dict(cut='expected overlap', half='halving', random='random', own='belief from the own scores', flat='all masks equally likely', set='best of 2^n masks').items(): put('questions_masks_' + st, ['object', 'group', 'system', 'way', '0', '1', '2', '3'], ([j, g, md, nm] + n3(r) for j, g, r in zip(Z[0]['idx'], Z[0]['group'], np.mean([z[way] for z in Z], 0))))
[f.close() for f in F.values()]; T = [(k, v, os.path.getsize(f'{OUT}/{k}.csv')) for k, v in sorted(count.items())]; [print(f'{k:28s} {v:7d} lines {b / 2 ** 20:6.2f} MiB') for k, v, b in T]; print('together', round(sum(b for _, _, b in T) / 2 ** 20, 1), 'MiB')
