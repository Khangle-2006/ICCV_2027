"""Collects every result file into paper/numbers.tex: \\n{key} in the text prints the value. Missing files are simply left out (the text then shows the key in red).
usage: so_lieu9.py S   (written to ligh_iccv2027/paper/numbers.tex, or to $NUMBERS, if that folder exists; also prints the keys)"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import HERE, ROOT, BIG
import sys, os, json, glob, re, numpy as np; S = sys.argv[1]; R5 = S + '/r5'; OUT = BIG + '/out'; L = BIG + '/log'; N = {}; rng = np.random.default_rng(0)


SEALED = BIG + '/sealed'; DONE = {}                                                                  # sealed results count only once the log says that the whole set is scored: name -> number of parts
for q in glob.glob(L + '/seal_*.txt'): DONE.update({f'{a}_{b}': int(n) for a, b, m, n in re.findall(r'^\S+ \S+ (\S+) (\S+): done, (\d+) of (\d+) parts', open(q).read(), re.M) if m == n})


def parts(pat, *keys):
    """a result that was computed in n parts (part i holds the objects i, i + n, i + 2 n, ...) -> its arrays in the order of the objects; None if there is none"""
    f = {int(re.search(r'_p(\d+)\.npz$', x)[1]): x for x in glob.glob(f'{R5}/{pat}_p*.npz') + (glob.glob(f'{SEALED}/{pat}_p*.npz') if pat in DONE else [])}; n = len(f)
    if not n: return None
    assert sorted(f) == list(range(n)) and n == DONE.get(pat, n), f'{pat}: part missing'; z = [np.load(f[i], allow_pickle=True) for i in range(n)]; out = {}
    for k in keys or z[0].files:
        if k not in z[0].files: continue
        v = [q[k] for q in z]; a = np.empty((sum(map(len, v)),) + v[0].shape[1:], np.result_type(*v)); assert all(len(a[i::n]) == len(q) for i, q in enumerate(v)), f'{pat}: the parts do not belong together'
        for i, q in enumerate(v): a[i::n] = q
        out[k] = a
    return out


def put(k, v, d=1): N[k] = v if isinstance(v, str) else f'{v:.{d}f}'
MISS = set()                                                                                                                        # rows that claim three seeds but have fewer; FINAL=1: write nothing as long as there are any


def boot(x, g=None, n=2000):
    """95 % interval of a mean; g: resample whole groups"""
    x = np.asarray(x, float)
    if g is None: b = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    else:
        u, i = np.unique(g, return_inverse=True); s = np.bincount(i, x); c = np.bincount(i).astype(float); j = rng.integers(0, len(u), (n, len(u))); b = s[j].sum(1) / c[j].sum(1)
    return np.percentile(b, [2.5, 97.5])


def seeds(fn, tags):
    v = [fn(t) for t in tags]; v = [x for x in v if x is not None]; 0 < len(v) < len(tags) and MISS.add(f'{tags[0]} .. {tags[-1]}: {len(v)} of {len(tags)}'); return (np.mean(v, 0), np.std(v, 0, ddof=1) if len(v) > 1 else None, len(v)) if v else None


def official(tag, which='all'):
    p = parts(f'off_{which}_{tag}', 'A', 'key')
    if p: return p['A'].mean(0) * 100
    p = parts(f'off_all_{tag}', 'A', 'key')
    if which == 'all' or not p: return None
    A, k = p['A'], p['key']
    if which in ('openx', 'entityseg'): j = np.array([q.startswith(which) for q in k.tolist()]); assert j.sum() == dict(openx=51, entityseg=496)[which]; return A[j].mean(0) * 100
    z = np.load(f'{S}/r5/spelke_split.npz'); dev = set(z['key'][z['dev']].tolist()); j = np.array([(q in dev) == (which == 'dev') for q in k.tolist()]); assert len(k) == 547 and j.sum() == {'dev': 147, 'test': 400}[which]; return A[j].mean(0) * 100


def one(st, tag, kind=''):
    p = parts(f'one_{st}_{tag}')
    if not p: return None
    R, g = p['R'], p['group'].astype(str); k = np.array([q.startswith(kind) for q in g]); R, g = R[k], g[k]
    if not len(R): return None
    if st.startswith(('fbms', 'motion')): return np.mean([R[g == c].mean(0) for c in np.unique(g)], 0) * 100                                # mean within a clip, then over clips
    return R.mean(0) * 100


def asked(st, tag, way):
    """IoU after 0, 1, 2, .. questions (or answers, or clicks), mean within a clip first for the motion set; way 'yes' / 'true': predicted and real share of replies that are yes; 'exp' / 'got': gain in IoU that the belief expects from a reply and the gain that it brought"""
    p = parts(f'ask_{st}_{tag}' + ('_mid' if way == 'mid' else ''))
    if not p: return None
    g = p['group']
    if way in ('yes', 'true'): return p['Y'][..., 0 if way == 'yes' else 1].mean(0)
    if way in ('exp', 'got'): x = 100 * (p['Y'][..., 3] - p['Y'][..., 2] if way == 'exp' else np.diff(p['cut'], axis=1)); return np.mean([x[g == c].mean(0) for c in np.unique(g)], 0) if st.startswith('motion') else x.mean(0)
    if way not in p: return None
    r = 100 * p[way]; return np.mean([r[g == c].mean(0) for c in np.unique(g)], 0) if st.startswith('motion') else r.mean(0)


def read_belief(tags):
    """belief9.py: development sets, chain of the trusted look, mean over seeds"""
    v = [json.load(open(f)) for t in tags for f in [f'{OUT}/belief_{t}.json'] if os.path.exists(f)]
    if not v: return
    for s, st in zip('scd', ('spelke_dev', 'coco_dev', 'davis_train')):
        m = lambda k: np.mean([x[st][k] for x in v], 0); put(f'bel.gap.{s}', 100 * m('gap_true'), 2); put(f'bel.gapq.{s}', 100 * m('gap_pred'), 2); put(f'bel.loses.{s}', m('chain_loses'), 3); put(f'bel.missing.{s}', m('mass_missing'), 3); put(f'bel.support.{s}', m('support'), 0)
        for k, a in (('exact', 'exact'), ('gain', 'gain'), ('overlap', 'overlap')): [put(f'set.{a}.{s}.{i + 1}', x) for i, x in enumerate(m(k))]
        for k, a in (('ask, value', 'value'), ('ask, halving', 'half'), ('ask, halving, middle', 'mid'), ('ask, random', 'random'), ('ask, value, updates', 'updates')): [put(f'askchain.{a}.{s}.{i}', x) for i, x in enumerate(m(k))] if all(k in x[st] for x in v) else None
    for k, w in (('gap', 'gap_true'), ('gapq', 'gap_pred')): x = [np.mean([y[st][w] for y in v]) for st in ('spelke_dev', 'coco_dev', 'davis_train')]; put(f'bel.{k}.lo', 100 * min(x), 2); put(f'bel.{k}.hi', 100 * max(x), 2)


def read_sets(tags):
    """belief9.py: what one-by-one answers lose against the exact set, and gain over the overlap rule; one mean over the seeds for every set of objects"""
    v = [json.load(open(f)) for t in tags for f in [f'{OUT}/belief_{t}.json'] if os.path.exists(f)]
    if not v: return
    d = {st: {k: np.mean([x[st][k] for x in v], 0) for k in ('exact', 'gain', 'overlap')} for st in ('spelke_dev', 'coco_dev', 'davis_train')}; e = np.array([x['exact'] - x['gain'] for x in d.values()]); o = np.array([x['gain'] - x['overlap'] for x in d.values()])
    put('set.exact2', e[:, 1].max()); put('set.exact36', np.abs(e[:, 2:6]).max()); put('set.overlap3.lo', o[:, 2].min()); put('set.overlap3.hi', o[:, 2].max())


def unseen(c): k = ~np.load(R5 + '/rev/evalcode/davis345_match.npz')['train']; assert len(k) == len(c) == 345 and k.sum() == 137; return c[k]                # DAVIS-345: only the frames from clips that no development set uses


def clicks(st, tag):
    f = 'davis345' if st == 'davis137' else st; p = parts(f'noc_{f}_{tag}')
    if not p and tag.startswith('dec'): p = parts(f'one_{f}_{tag}'); p = p and dict(c=p['R'][:, 1:2])                                     # the mask decoder takes one click
    if not p: return None
    c = p['c']; c = unseen(c) if st == 'davis137' else c; noc = lambda t: np.mean([(np.argmax(q >= t) + 1 if (q >= t).any() else len(q)) for q in c]); return np.array([100 * c[:, 0].mean(), 100 * c[:, 4].mean() if c.shape[1] > 4 else np.nan, 100 * c[:, -1].mean(), noc(.85), noc(.90)])


def interval(pat, tags, col, against=None, kind='', test=False):
    """mean over seeds and 95 % interval by picture (fbms, motion: by clip); against: tags of a second model -> the same for the difference on the same objects.
    pat: 'one_cocopan', 'noc_sbd', 'off_all'...; col: a column of R, c or A, or 'noc85' / 'noc90'; kind: 'thing', 'stuff', 'part', 'whole'; test: only the 400 SpelkeBench pictures"""
    key, name = {'one': ('R', 'group'), 'noc': ('c', 'name'), 'off': ('A', 'key')}[pat[:3]]
    def rows(tags):
        X, G = [], None
        for t in tags:
            p = parts(f'{pat}_{t}', key, name)
            if not p and pat.startswith('noc') and t.startswith('dec'): p = parts(f'one{pat[3:]}_{t}'); p = dict(c=p['R'][:, 1:2], name=parts(f'{pat}_{M["ours"][0]}')['name'])
            assert p, f'no result file {pat}_{t}'; v, g = p[key], p[name].astype(str); assert len(v) == len(g); assert G is None or np.array_equal(g, G), 'not the same objects'; G = g
            if isinstance(col, str): ok = v >= int(col[3:]) / 100; X.append(np.where(ok.any(1), ok.argmax(1) + 1, v.shape[1]))
            else: X.append(100 * v[:, col])
        return np.mean(X, 0), G
    x, g = rows(tags)
    if against: y, h = rows(against); assert np.array_equal(g, h), 'not the same objects'; x = x - y
    k = np.array([q.startswith(kind) for q in g]); x, g = x[k], np.array([q.split('/')[-1] for q in g[k]])
    if test: z = np.load(f'{S}/r5/spelke_split.npz'); k = ~np.isin(g, z['key'][z['dev']].astype(str)); assert k.sum() == 400; x, g = x[k], g[k]
    if pat == 'noc_berkeley': g = np.array([re.sub('[a-z]$', '', q) for q in g])                                             # 189011, 189011a, 189011b are one picture
    if pat in ('noc_davis345', 'one_davis345'): g = np.load(R5 + '/rev/evalcode/davis345_match.npz')['clip'].astype(str); assert len(g) == len(x) == 345                # frames of one clip show the same object
    if pat.startswith(('one_fbms', 'one_motion')): x = np.array([x[g == c].mean() for c in np.unique(g)]); g = None
    return x.mean(), boot(x, g)


def lead(st, tags, way, k):
    """IoU after k replies, ours minus another way of asking, mean over seeds, with a 95 % interval by picture (motion, DAVIS-345: by clip)"""
    P = [parts(f'ask_{st}_{t}') for t in tags if f'ask_{st}_{t}' in DONE]; Q = [parts(f'ask_{st}_{t}_mid') for t in tags if f'ask_{st}_{t}' in DONE] if way == 'mid' else P
    if not P or any(p is None for p in (*P, *Q)): return None
    len(P) < len(tags) and MISS.add(f'ask {st} {way}: {len(P)} of {len(tags)}'); assert all(np.array_equal(p['idx'], q['idx']) and np.mean(abs(p['cut'][:, 0] - q[way][:, 0]) <= .02) > .97 and abs(p['cut'][:, 0].mean() - q[way][:, 0].mean()) < .003 for p, q in zip(P, Q)), 'not the same objects'                       # the second halving was scored in 32 bit, the rest in 16 or 32: 8 of 528 first answers on SpelkeBench differ
    x = 100 * np.mean([p['cut'][:, k] - q[way][:, k] for p, q in zip(P, Q)], 0); g = np.load(R5 + '/rev/evalcode/davis345_match.npz')['clip'].astype(str) if st == 'davis345' else P[0]['group'].astype(str); assert len(g) == len(x)
    if st.startswith('motion'): x = np.array([x[g == c].mean() for c in np.unique(g)]); g = None
    return x.mean(), boot(x, g)


def over_pokes(tag):
    """mean IoU of every poke with its own segment over the 1,865 pokes of the 400 pictures: the measure of the version before this one (62.5 over its three seeds)"""
    if f'off_all_{tag}' not in DONE: return None
    z = np.load(f'{S}/r5/spelke_split.npz'); dev = set(z['key'][z['dev']].tolist()); v = []
    for f in sorted(glob.glob(f'{SEALED}/off_all_{tag}_p*.npz')): q = np.load(f, allow_pickle=True); t = np.array([k not in dev for k in q['key'].tolist()]); v.append(q['strict'][t[q['im']]])
    v = np.concatenate(v); assert len(v) == 1865, (tag, len(v)); return np.array([v.mean() * 100])


M = dict(ours=[f'final_s{s}' for s in range(3)], dec=[f'dec_s{s}' for s in range(3)], rule=['rule'], v4=['v4_s0'], sam=['sam_b'])
r = seeds(over_pokes, M['ours']); r and (put('pokes.ours', r[0][0]), put('pokes.last', 62.5), put('pokes.gain', r[0][0] - 62.45))
for m, tags in M.items():
    for w in ('all', 'test', 'dev', 'openx', 'entityseg'):
        r = seeds(lambda t: official(t, w), tags)
        if r: [put(f'off.{w}.{m}.{k}', v) for k, v in zip(('ar', 'miou', 'miou2', 'strict', 'strictar'), r[0])]; r[1] is not None and [put(f'off.{w}.{m}.{k}.sd', v) for k, v in zip(('ar', 'miou', 'miou2', 'strict', 'strictar'), r[1])]
    for st in ('fbms_test', 'fbms_train', 'motion_test', 'motion_dev', 'motion_home', 'pin_val', 'pin_train', 'pinpub_val', 'cocopan', 'cocopan_dev', 'spelke_dev', 'coco_dev', 'davis_train'):
        for kd in {'pin': ('part', 'whole'), 'coc': ('', 'thing', 'stuff')}.get(st[:3], ('',)) if st != 'coco_dev' else ('',):
            r = seeds(lambda t: one(st, t, kd), tags)
            if r: v = r[0]; K = len(v) - 2; b = f'one.{st}{"." + kd if kd else ""}.{m}'; put(b + '.tok', v[0]); put(b, v[1]); K >= 3 and put(b + '.3', v[3]); put(b + f'.{K}', v[K]); put(b + '.pred', v[-1]); r[1] is not None and (put(b + '.sd', r[1][1]), put(b + f'.{K}.sd', r[1][K]))
    for st in ('grabcut', 'berkeley', 'davis345', 'davis137', 'sbd', 'davis_train', 'coco_dev'):
        r = seeds(lambda t: clicks(st, t), tags)
        if r and m == 'dec': put(f'clk.{st}.{m}.i1', r[0][0]); r[1] is not None and put(f'clk.{st}.{m}.i1.sd', r[1][0])
        elif r: [put(f'clk.{st}.{m}.{k}', v, 2 if 'noc' in k else 1) for k, v in zip(('i1', 'i5', 'i20', 'noc85', 'noc90'), r[0])]; r[1] is not None and [put(f'clk.{st}.{m}.{k}.sd', v, 2 if 'noc' in k else 1) for k, v in zip(('i1', 'i5', 'i20', 'noc85', 'noc90'), r[1])]
    for st in ('spelke', 'motion_test', 'davis345', 'spelke_dev', 'coco_dev', 'davis_train', 'motion_dev'):
        for way in ('cut', 'half', 'mid', 'random', 'user', 'set', 'yes', 'true', 'exp', 'got'):
            r = seeds(lambda t: asked(st, t, way), tags)
            if r: [put(f'ask.{st}.{m}.{way}.{k}', v, 2 if way in ('yes', 'true') else 1) for k, v in enumerate(r[0])]; r[1] is not None and [put(f'ask.{st}.{m}.{way}.{k}.sd', v, 2 if way in ('yes', 'true') else 1) for k, v in enumerate(r[1])]


def have(pat, tags): return all(parts(f'{pat}_{t}', 'A', 'R', 'c') or (t.startswith('dec') and parts(f'one{pat[3:]}_{t}', 'R')) for t in tags)
def ci(k, r, d=1): put(k + '.lo', r[1][0], d); put(k + '.hi', r[1][1], d); put(k + '.mean', r[0], d); put(k + '.plus', f'{r[0]:+.{d}f}')


O = M['ours']
for st in ('spelke', 'motion_test', 'davis345', 'spelke_dev', 'coco_dev', 'davis_train', 'motion_dev'):
    for way in ('half', 'mid', 'random', 'set'):
        for k in (1, 3):
            r = lead(st, O, way, k)
            if r: ci(f'diffask.{st}.{way}.{k}', r); way == 'set' and put(f'behind.{st}.{k}', -r[0])
# 95 % intervals by picture (or clip), also of the difference to each control on the same objects
for pat, name, cols, kinds in (('off_all', 'off', {'ar': 0, 'miou': 1, 'strict': 3}, ('',)), ('one_fbms_test', 'one.fbms_test', {'': 1}, ('',)), ('one_motion_test', 'one.motion_test', {'': 1}, ('',)), ('one_cocopan', 'one.cocopan', {'': 1, '6': 6}, ('', 'thing', 'stuff')),
                               ('one_pin_val', 'one.pin_val', {'': 1, '10': 10}, ('part', 'whole')), ('noc_grabcut', 'clk.grabcut', {'i1': 0, 'noc90': 'noc90'}, ('',)), ('noc_berkeley', 'clk.berkeley', {'i1': 0, 'noc90': 'noc90'}, ('',)), ('noc_davis345', 'clk.davis345', {'i1': 0, 'noc90': 'noc90'}, ('',)), ('noc_sbd', 'clk.sbd', {'i1': 0, 'noc90': 'noc90'}, ('',))):
    if not have(pat, O): continue
    for kd in kinds:
        for c, j in cols.items():
            b = '.'.join(q for q in (name, kd, c) if q); dg = 2 if 'noc' in c else 1; f = {'kind': kd}
            for w, tst in ((('all', False), ('test', True)) if name == 'off' else (('', False),)):
                b2 = f'off.{w}.{c}' if name == 'off' else b; ci('ci.' + b2, interval(pat, O, j, test=tst, **f), dg)
                for m in ('dec', 'rule', 'sam'):
                    if have(pat, M[m]) and not (m == 'dec' and 'noc' in str(j)): ci(f'diff.{m}.' + b2, interval(pat, O, j, against=M[m], test=tst, **f), dg)
import torch                                                                                                                      # ablations on the development sets: name -> (file pattern, kind)
DEV3 = ('spelke_dev', 'coco_dev', 'davis_train')
for st in ('grabcut', 'berkeley', 'davis345', 'sbd'):                                                                                             # on how many images LIGH needs fewer / more clicks than untrained growth
    b = parts(f'noc_{st}_rule'); w = []
    for tg in M['ours']:
        a = parts(f'noc_{st}_{tg}'); k = lambda q, v: np.where((q >= v).any(1), (q >= v).argmax(1) + 1, q.shape[1])
        if a and b: assert a['c'].shape == b['c'].shape; w.append([100 * np.mean(k(a['c'], v) < k(b['c'], v)) for v in (.85, .9)] + [100 * np.mean(k(a['c'], v) > k(b['c'], v)) for v in (.85, .9)] + [np.median(k(a['c'], .9)), np.median(k(b['c'], .9))])
    w and [put(f'clk.{st}.{n}', v, 0) for n, v in zip(('fewer85', 'fewer90', 'more85', 'more90', 'med90', 'medrule90'), np.mean(w, 0))]

def hist(f):
    """one look: IoU of the chosen and of the best stop on the three dev sets, and the parameters"""
    if not os.path.exists(f): return None
    c = torch.load(f, map_location='cpu', weights_only=False); h = c['hist'][-1]; return np.array([100 * h[k][i] for i in (0, 1) for k in DEV3] + [c['npar'] / 1e6]) if DEV3[0] in h else None
def stage2(f):
    if not os.path.exists(f): return None
    c = torch.load(f, map_location='cpu', weights_only=False); return np.array([100 * c['dev'][k][0] for k in DEV3])
for nm in ('full', 'nocurve', 'nocontent', 'nospring', 'soft', 'own'):
    r = seeds(lambda s: hist(f'{OUT}/R_{nm}_s{s}.pt'), (0, 1, 2))
    if r: [put(f'abl.one.{nm}.{k}', v, 2 if k == 'par' else 1) for k, v in zip(('s', 'c', 'd', 's.best', 'c.best', 'd.best', 'par'), r[0])]; put(f'abl.one.{nm}.mean', r[0][:3].mean()); r[1] is not None and [put(f'abl.one.{nm}.{k}.sd', v) for k, v in zip('scd', r[1])]
for b in ('dinov2_s', 'pe_s', 'dinov3_s', 'dinov3_sp', 'tips_b'):                                                                                # the first stage on other backbones; untrained growth on each
    r = hist(f'{OUT}/B_{b}_s0.pt')
    if r is not None: [put(f'bb.{b}.{k}', v) for k, v in zip(('s', 'c', 'd', 's.best', 'c.best', 'd.best'), r)]; put(f'bb.{b}.mean', r[:3].mean())
    m = re.findall(r'one threshold R > [\d.]+: [\d. ]+ mean ([\d.]+)', open(f'{L}/B0_{b}.txt').read()) if os.path.exists(f'{L}/B0_{b}.txt') else []
    if m: put(f'bb.{b}.rule', float(m[-1]))
for nm in ('full', 'regret', 'belief', 'separate', 'nosize'):
    r = seeds(lambda s: stage2(f'{OUT}/A_s{s}_{nm}.pt'), (0, 1, 2))
    if r: [put(f'abl.four.{nm}.{k}', v) for k, v in zip('scd', r[0])]; put(f'abl.four.{nm}.mean', r[0][:3].mean()); r[1] is not None and [put(f'abl.four.{nm}.{k}.sd', v) for k, v in zip('scd', r[1])]
J = [json.load(open(f))['reader'] for s in (0, 1, 2) for f in [f'{OUT}/A_s{s}.json'] if os.path.exists(f)]                              # the values of the reader alone: the largest among the regions that no window cuts
if J: v = 100 * np.mean([[j[st][1] for st in DEV3] for j in J], 0); [put(f'abl.four.alone.{k}', x) for k, x in zip('scd', v)]; put('abl.four.alone.mean', v.mean())
for nm in ('nocurve', 'nocontent', 'nospring'):                                                                                      # what the full model has over an ablated one, mean of the three sets: mean and spread over the seeds
    d = [a[:3].mean() - b[:3].mean() for s in (0, 1, 2) for a, b in [(hist(f'{OUT}/R_full_s{s}.pt'), hist(f'{OUT}/R_{nm}_s{s}.pt'))] if a is not None and b is not None]
    if d: put(f'abl.gain.{nm}', np.mean(d)); len(d) > 1 and put(f'abl.gain.{nm}.sd', np.std(d, ddof=1))
f0 = stage2(f'{OUT}/A_s0_full.pt')                                                                                                     # less video: a quarter and a sixteenth of the clips, seed 0, both stages, against all clips (seed 0)
for n in (1368, 342):
    r = stage2(f'{OUT}/A_c{n}_s0_full.pt')
    if r is not None and f0 is not None: [put(f'less.{n}.{k}', v) for k, v in zip('scd', r)]; put(f'less.{n}.mean', r.mean()); put(f'less.{n}.loss', f0.mean() - r.mean()); [put(f'less.5471.{k}', v) for k, v in zip('scd', f0)]; put('less.5471.mean', f0.mean())
for nm in ('regret', 'separate', 'imagined'):
    d = [a[:3].mean() - b[:3].mean() for s in (0, 1, 2) for a, b in [(stage2(f'{OUT}/A_s{s}_full.pt'), stage2(f'{OUT}/A_s{s}_{nm}.pt'))] if a is not None and b is not None]
    if d: put(f'abl.gain.{nm}', np.mean(d)); len(d) > 1 and put(f'abl.gain.{nm}.sd', np.std(d, ddof=1))
d = [a[:3].mean() - b[:3].mean() for s in (0, 1, 2) for a, b in [(stage2(f'{OUT}/A_s{s}_full.pt'), hist(f'{OUT}/R_full_s{s}.pt'))] if a is not None and b is not None]
if d: put('abl.gain.looks', np.mean(d)); 'abl.four.alone.mean' in N and 'abl.four.full.mean' in N and put('abl.gain.alone', float(N['abl.four.full.mean']) - float(N['abl.four.alone.mean']))
read_belief([f'final_s{s}' for s in (0, 1, 2)]); read_sets([f'final_s{s}' for s in (0, 1, 2)])


def chains(nm, k):
    """belief9.py of one ablated second stage, mean over sets and seeds; None if a file is missing"""
    f = [f'{OUT}/belief_A_s{s}_{nm}.json' for s in (0, 1, 2)]; return np.mean([[x[st][k] for st in DEV3] for x in (json.load(open(q)) for q in f)], (0, 1)) if all(map(os.path.exists, f)) else None


for nm in ('full', 'regret', 'separate', 'imagined'):                                                                                # first answer, after three questions, best of four answers (chain of the trusted look, all four looks)
    for k, a in (('ask, value', 'ask'), ('ask, value, updates', 'askit'), ('gain', 'set')):
        v = chains(nm, k)
        if v is not None: [put(f'abl.{a}.{nm}.{i}', x) for i, x in enumerate(v)]
if chains('regret', 'gain') is not None: a, b, q, r = chains('full', 'gain'), chains('regret', 'gain'), chains('full', 'ask, value'), chains('regret', 'ask, value'); put('abl.regret.gain', b[0] - a[0]); put('abl.regret.loss3', q[3] - r[3]); put('abl.regret.loss4', a[3] - b[3]); put('abl.regret.loss8', a[7] - b[7])
f = [f'{OUT}/looks_final_s{s}.json' for s in (0, 1, 2)]                                                                             # looks9.py: which look next, when to stop
if all(map(os.path.exists, f)):
    J = [json.load(open(q)) for q in f]
    for s, st in zip('scd', DEV3):
        for a, k in (('belief', 'pooled belief'), ('tokens', 'about 200 tokens'), ('random', 'random'), ('wide', 'order 1 3 2 1.5'), ('two', 'order 1 2 3 1.5'), ('step', 'order 1 1.5 2 3'), ('hindsight', 'hindsight')): [put(f'look.{a}.{s}.{i + 1}', x) for i, x in enumerate(np.mean([j[st][k] for j in J], 0))]
        c = [[q for q in j[st]['pooled belief, stop at gain t: (t, looks, IoU)'] if q[0] == 0][0] for j in J]; put(f'look.stop.{s}.n', np.mean([q[1] for q in c]), 2); put(f'look.stop.{s}', np.mean([q[2] for q in c]))
    for a in ('belief', 'tokens', 'random', 'wide', 'two', 'step', 'hindsight'): [put(f'look.{a}.mean.{i}', np.mean([float(N[f'look.{a}.{s}.{i}']) for s in 'scd'])) for i in (1, 2, 3, 4)]
    put('look.gain.wide', float(N['look.belief.mean.2']) - max(float(N['look.wide.mean.2']), float(N['look.two.mean.2'])))                              # second look: the belief against the best fixed zoom
    put('look.stop.mean', np.mean([float(N[f'look.stop.{s}']) for s in 'scd'])); put('look.stop.n', np.mean([float(N[f'look.stop.{s}.n']) for s in 'scd']), 1)
f = [f'{OUT}/several_final_s{s}.json' for s in (0, 1, 2)]                                                                          # several9.py: further answers, with the looks taken or all of them, one belief or the average
if all(map(os.path.exists, f)):
    J = [json.load(open(q)) for q in f]
    for a, k in (('ours', 'looks chosen, average belief'), ('own', 'looks chosen, trusted look'), ('allown', 'all looks, trusted look'), ('all', 'all looks, average belief'), ('firstavg', 'first by the average belief, looks chosen'), ('overlap', 'overlap below one half, looks chosen')):
        v = np.mean([j[k]['iou'] for j in J], 0); [put(f'several.{a}.{s}.{i + 1}', x) for s, y in zip('scd', v) for i, x in enumerate(y)]; [put(f'several.{a}.mean.{i + 1}', x) for i, x in enumerate(v.mean(0))]
f = [f'{OUT}/final_s{s}.pt' for s in (0, 1, 2)]                                                                                      # how well a chain holds a thing of n tokens
if all(map(os.path.exists, f)):
    c = np.mean([torch.load(q, map_location='cpu', weights_only=False)['legible'] for q in f], 0); mid = np.exp((np.arange(14) + .5) / 14 * np.log(1200)); at = lambda n: np.interp(np.log(n), np.log(mid), c)
    put('hold.2', at(2), 2); put('hold.900', at(900), 2); put('hold.max', c.max(), 2); put('hold.argmax', mid[c.argmax()], 0); put('hold.list', ', '.join(f'{x:.2f} ({n:.0f})' for n, x in zip(mid, c)) + ' (in brackets: tokens)')
def js(pat, tags=(0, 1, 2)):
    v = [json.load(open(q)) for q in (f'{OUT}/' + pat.format(s=s) for s in tags) if os.path.exists(q)]; len(v) < len(tags) and MISS.add(f'{pat}: {len(v)} of {len(tags)}'); return v


D = {c: [np.load(f)['R'][:, 1].mean() * 100 for st in DEV3 for f in [f'{R5}/exp/detail/{st}_cap{c}.npz'] if os.path.exists(f)] for c in (128, 168, 256, 0)}           # detail1.py: first answer when the network sees images of another longer side (0: the full image)
for c, v in D.items(): c and len(v) == 3 and (put(f'detail.{c}', np.mean(v)), [put(f'detail.{s}.{c}', x) for s, x in zip('sc', v)])                                                                # the images of the first two sets are stored at 256 pixels: no 'full' there
for nm, pat in (('d', 'davis_train_cap{c}.npz'), ('cp', 'one_cocopan_dev_cap{c}_p0.npz')): [put(f'detail.{nm}.{c or "full"}', np.load(f)['R'][:, 1].mean() * 100) for c in (128, 168, 256, 0) for f in [f'{R5}/exp/detail/' + pat.format(c=c)] if os.path.exists(f)]
if 'detail.d.256' in N and 'detail.d.full' in N: put('detail.d.loss', float(N['detail.d.256']) - float(N['detail.d.full']))
if os.path.exists(f'{OUT}/detail_ci.json'): q = json.load(open(f'{OUT}/detail_ci.json'))['mean']; [put('detail.gain168' + a, x) for a, x in zip(('', '.lo', '.hi'), q)]                          # detail_ci.py: longer side 168 instead of 256 pixels
if os.path.exists(f'{OUT}/detail_size.json'):                                                                                        # detail_size.py: the same by the size of the segment, COCO practice images
    q = json.load(open(f'{OUT}/detail_size.json')); put('detail.cp.n', f"{sum(q['n']):,}".replace(',', '{,}')); [put(f'detail.size.{nm}.{i}' + e, x) for c, nm in (('cap0', 'full'), ('cap256g1', 'graded')) if 'gain ' + c in q for i, v in enumerate(q['gain ' + c]) for e, x in zip(('', '.lo', '.hi'), v)]; [put(f'detail.cp.{nm}', q['mean'][c]) for c, nm in (('cap256g1', 'graded'),) if c in q['mean']]; [put(f'detail.size.loss.{nm}.{i}', -v[0]) for c, nm in (('cap0', 'full'), ('cap256g1', 'graded')) if 'gain ' + c in q for i, v in enumerate(q['gain ' + c])]
if os.path.exists(f'{OUT}/two.json'):                                                                                               # two_sum.py: one click, two true answers (a part and the whole thing), test images; mean over both truths, for the parts (.part) and the wholes (.whole)
    q = json.load(open(f'{OUT}/two.json')); put('two.n', str(q['n'])); put('two.separates', q['separates'], 0); q['seeds'] < 3 and MISS.add(f"two truths: {q['seeds']} of 3")
    for w in ('cut', 'mid', 'random', 'user', 'set'): [put(f'two.{w}.{i}' if e == 'both' else f'two.{e}.{w}.{i}', v[0]) for e in ('both', 'part', 'whole') for i, v in enumerate(q[w][e])]
    for w in ('mid', 'random', 'user', 'set'): [put(f'two.diff.{w}.{i}{e}', x) for i, v in enumerate(q['cut-' + w]['both']) if i for e, x in zip(('.mean', '.lo', '.hi'), v)]
if os.path.exists(f'{OUT}/known.json'):                                                                                             # known_sum.py: questions on practice clips, undecided points counted as 'no' (k0) or left out (k1)
    q = json.load(open(f'{OUT}/known.json')); put('known.share', q['share']['value'], 0); put('known.n', str(q['k1']['n'])); put('known.clips', str(q['k1']['clips'])); [put(f'known.{k}.{w}.{i}', x) for k in ('k0', 'k1') for w in ('cut', 'mid', 'random') for i, x in enumerate(q[k][w])]; [put(f'known.{k}.{w}.{i}', x, 2) for k in ('k0', 'k1') for w in ('yes', 'true') for i, x in enumerate(q[k][w])]; [ci(f'known.diff.{k}.{w}.{i}', (q[k][f'{w}.{i}'][0], q[k][f'{w}.{i}'][1:])) for k in ('k0', 'k1') for w in ('mid', 'random') for i in (1, 3)]
if os.path.exists(f'{OUT}/known_test.json'):                                                                                        # known_test_sum.py: the same on the test clips, all seeds
    q = json.load(open(f'{OUT}/known_test.json')); put('knownt.share', q['share']['value'], 0); put('knownt.n', str(q['k1']['n'])); put('knownt.clips', str(q['k1']['clips'])); q['k1']['seeds'] < 3 and MISS.add(f"known points on test clips: {q['k1']['seeds']} of 3")
    [put(f'knownt.{k}.{w}.{i}', x) for k in ('k0', 'k1') for w in ('cut', 'mid', 'random') if w in q[k] for i, x in enumerate(q[k][w])]; [put(f'knownt.{k}.{w}.{i}', x, 2) for k in ('k0', 'k1') for w in ('yes', 'true') for i, x in enumerate(q[k][w])]
    [ci(f'knownt.diff.k1.{w}.{i}', (q['k1'][f'{w}.{i}'][0], q['k1'][f'{w}.{i}'][1:])) for w in ('mid', 'random') for i in (1, 2, 3)]; [put(f'knownt.{k}.gain.{i}', q[k]['cut'][i] - q[k]['cut'][0]) for k in ('k0', 'k1') for i in (1, 2, 3)]
for w in ('train', 'test'):                                                                                                                 # nested2.py: are the answers for one point nested?
    if os.path.exists(f'{OUT}/nested_{w}.json'):
        q = json.load(open(f'{OUT}/nested_{w}.json'))[w]; [put(f'nest.{w}.{k}', f'{int(q[a]):,}'.replace(',', '{,}')) for k, a in (('pairs', 'pairs'), ('n', 'n differ'), ('clips', 'differ clips'))]; put(f'nest.{w}.differ', q['differ'], 0); put(f'nest.{w}.ratio', q['ratio'])
        for k in ('inside', 'other', 'disc'): put(f'nest.{w}.{k}', q[k][0], 0); put(f'nest.{w}.{k}.lo', q[k][1], 0); put(f'nest.{w}.{k}.hi', q[k][2], 0)
        for a, b in (('0.60/0.90', 'lowiou'), ('0.75/0.80', 'loose'), ('0.75/0.95', 'strict')): put(f'nest.{w}.{b}', q['cuts'][a][1], 0)
J = js('decide_s{s}.json')                                                                                                           # decide.py: the same chain and the same values, cut in other ways
for a, k in (('value', 'argmax value (ours)'), ('mode', 'most probable stop'), ('avg3', 'average map > 0.3'), ('avg5', 'average map > 0.5'), ('avg7', 'average map > 0.7'), ('rankiou', 'RankIoU on the average map'), ('otsu', 'Otsu on the average map'), ('fixed', 'one fixed size (chosen on this set)'), ('best', 'best stop (oracle)')):
    if J: v = [np.mean([j[k][st] for j in J]) for st in DEV3]; [put(f'cut.{a}.{s}', x) for s, x in zip('scd', v)]; put(f'cut.{a}.mean', np.mean(v))
if J: [put(f'cut.loss.{a}', np.mean([j['argmax value (ours)'][st] - j[k][st] for j in J for st in DEV3])) for a, k in (('avg3', 'average map > 0.3'), ('avg5', 'average map > 0.5'), ('avg7', 'average map > 0.7'), ('rankiou', 'RankIoU on the average map'), ('otsu', 'Otsu on the average map'), ('mode', 'most probable stop'), ('fixed', 'one fixed size (chosen on this set)'))]
if os.path.exists(f'{OUT}/member.json'):                                                                                             # member9.py, member_sum.py: the belief against true regions, ring by ring, on the test sets
    for st, o in json.load(open(f'{OUT}/member.json')).items():
        put(f'mem.{st}.ece', 100 * o['ece']); put(f'mem.{st}.skill', 100 * o['skill'], 0); [put(f'mem.{st}.skill.{k}', 100 * v, 0) for k, v in zip(('lo', 'hi'), o['skill_ci'])]; put(f'mem.{st}.brier', o['brier'], 3); put(f'mem.{st}.prior', o['prior'], 3); put(f'mem.{st}.in80', 100 * o['in80'], 0); put(f'mem.{st}.in50', 100 * o['in50'], 0); put(f'mem.{st}.err', o['err_log2'], 2); put(f'mem.{st}.one', o['one_log2'], 2); put(f'mem.{st}.n', f"{o['n']:,}".replace(',', '{,}')); put(f'mem.{st}.above', 100 * o['above'], 0); r_ = np.array(o['rel']); g_ap = 100 * abs(r_[:, 0] - r_[:, 1]); put(f'mem.{st}.plain', g_ap.mean()); put(f'mem.{st}.doubt', (g_ap * r_[:, 2])[1:9].sum() / r_[1:9, 2].sum()); put(f'mem.{st}.doubt.share', 100 * r_[1:9, 2].sum() / r_[:, 2].sum(), 0); put(f'mem.{st}.worst', g_ap.max(), 0); put(f'mem.{st}.below', 100 * o['below'], 0); put(f'mem.{st}.rank', o['rank'], 2); put(f'mem.{st}.seeds', o['seeds'], 0)
J = js('err_final_s{s}.json')                                                                                                        # err9.py: what the wrong answers look like
for s, st in zip('scd', DEV3):
    for k in ('iou', 'right', 'part', 'more', 'other', 'best', 'lost', 'badbest'): J and k in J[0][st] and put(f'err.{k}.{s}', np.mean([j[st][k] for j in J]), 0 if k in ('right', 'part', 'more', 'other') else 1)
for nm in ('full', 'regret', 'separate', 'imagined'):
    J = [j['held-out motion clips']['raw'] for j in js('calib_A_s{s}_' + nm + '.json')]
    if J: [put(f'abl.four.{nm}.{a}', 100 * np.mean([j[k] for j in J]), 0) for a, k in (('pred', 'chosen_predicted'), ('true', 'chosen_true'))]; put(f'abl.four.{nm}.gap', 100 * np.mean([j['chosen_predicted'] - j['chosen_true'] for j in J]))
J = js('calib_A_s{s}_full.json')
if J: [put(f'cal.held.w.{a}', 100 * np.mean([j['held-out motion clips']['raw'][k] for j in J])) for a, k in (('pred', 'weighted_predicted'), ('true', 'weighted_true'))]
J = js('calib_A_s{s}_full.json')                                                                                                      # calib9.py: predicted value against the truth, on held-out motion and on drawn masks
for s, st in zip(('held', 's', 'c', 'd'), ('held-out motion clips',) + DEV3):
    for w in ('raw', 'corrected'):
        for a, k in (('pred', 'chosen_predicted'), ('true', 'chosen_true'), ('ece', 'ece_all_stops'), ('ecechosen', 'ece_chosen')): J and put(f'cal.{s}.{w}.{a}', 100 * np.mean([j[st][w][k] for j in J]))
        w == 'raw' and J and put(f'cal.{s}.over', 100 * np.mean([j[st][w]['chosen_predicted'] - j[st][w]['chosen_true'] for j in J]), 0)
        J and put(f'cal.{s}.{w}.corr', np.mean([j[st][w]['corr_chosen'] for j in J]), 2)
REC = [f'+ human masks, {v} steps' for v in ('value error, 300', 'fine-tuned, 300', 'value error, 800')]; J = [j for j in js('ceil_final_s{s}.json') if all(q in j for q in REC)]; HUM = max(REC, key=lambda q: np.mean([j[q] for j in J])) if J else ''; J and print('ceiling test, best recipe:', HUM)                                                                                                       # ceil9.py: the across-look layers trained further on human masks (a diagnosis)
for a, k in (('motion', 'motion only'), ('human', HUM), ('best', 'best region')): J and [put(f'ceil.{a}.{s}', v) for s, v in zip('scd', np.mean([j[k] for j in J], 0))]
J = js('dec_s{s}.json')                                                                                                              # dec9.py: the mask decoder on the development sets
for s, st in zip('scd', DEV3): J and (put(f'dec.four.{s}', 100 * np.mean([j['dev'][st]['chosen'][0] for j in J])), put(f'dec.one.{s}', 100 * np.mean([j['dev'][st]['one_look'] for j in J])), put(f'dec.best.{s}', 100 * np.mean([j['dev'][st]['best'] for j in J])))
if J: put('par.dec', J[0]['npar'] / 1e6, 1); [put(f'dec.{k}.mean', np.mean([float(N[f'dec.{k}.{s}']) for s in 'scd'])) for k in ('four', 'one', 'best')]
DV = {st: [np.load(f) for s in (0, 1, 2) for f in [f'{OUT}/decdev_dec_s{s}_{st}.npz'] if os.path.exists(f)] for st in DEV3}
if all(DV.values()):
    for a, k in (('four', 'first, 4 look, ours'), ('one', 'first, 1 look, ours'), ('plain', 'first, 4 look, plain'), ('over', 'best of, overlap'), ('top', 'best of, top')):
        v = np.mean([np.mean([100 * z[k].mean(0) for z in DV[st]], 0) for st in DEV3], 0); [put(f'decdev.{a}.{i + 1}', x) for i, x in enumerate(v)] if np.ndim(v) else put(f'decdev.{a}', v)
f = [f'{OUT}/R_full_s0.pt', f'{OUT}/final_s0.pt']
if all(map(os.path.exists, f)): a, b = torch.load(f[0], map_location='cpu', weights_only=False)['npar'], sum(v.numel() for k, v in torch.load(f[1], map_location='cpu', weights_only=False)['sd'].items() if k != 'mask'); put('par.reader', a / 1e6, 2); put('par.across', b / 1e6, 2); put('par.own', (a + b) / 1e6, 1)
for f in glob.glob(f'{OUT}/cost*.json'):                                                                                             # cost9.py
    j = json.load(open(f)); h = os.path.basename(f)[:-5]; [put(f'{h}.ours.{n}.ms', j[f'looks_{n}']['ms'], 0) for n in (1, 2, 3, 4)]; [put(f'{h}.then.{k}', v, 0) for k, v in j['two_looks_then'].items()]; put(f'{h}.frozen.mb', j['weights_MB']['frozen'], 0); put(f'{h}.learned.mb', j['weights_MB']['learned'], 1)
    for who, d in (('ours', j), ('dec', j.get('decoder', {}))): [(put(f'{h}.{who}.{n}.ms', d[f'looks_{n}']['ms'], 0), d[f'looks_{n}']['peak_MB'] and put(f'{h}.{who}.{n}.mb', d[f'looks_{n}']['peak_MB'], 0)) for n in (1, 2, 3, 4) if f'looks_{n}' in d]
if os.path.exists(f'{OUT}/bysize.json'):                                                                                                       # bysize9.py: COCO panoptic by the size of the segment
    j = json.load(open(f'{OUT}/bysize.json')); [(put(f'size.n.{i}', n, 0), put(f'size.share.{i}', 100 * n / sum(j['n']), 0)) for i, n in enumerate(j['n'])]
    [(put(f'size.nthing.{i}', a, 0), put(f'size.nstuff.{i}', b, 0)) for i, (a, b) in enumerate(zip(j['things'], j['stuffs']))]; th, su = np.array(j['things']), np.array(j['stuffs']); put('size.small.thing', 100 * th[0] / th.sum(), 0); put('size.small.stuff', 100 * su[0] / su.sum(), 0)
    for who in ('ours', 'dec', 'rule', 'sam'):
        tg = [q for q in M[who] if q in j]; 0 < len(tg) < len(M[who]) and MISS.add(f'COCO by size, {who}: {len(tg)} of {len(M[who])}')
        if tg: [put(f'size.{who}.{k}.{i}', v) for k in ('first', 'best6', 'thing', 'stuff') for i, v in enumerate(np.mean([j[q][k] for q in tg], 0))]; put(f'size.{who}.gap', np.mean([j[q]['gap'] for q in tg]), 0); put(f'size.{who}.raw', np.mean([j[q]['raw'] for q in tg])); put(f'size.{who}.stuffahead', -np.mean([j[q]['raw'] for q in tg])); [put(f'size.{who}.{k}.{e}', v) for k in ('gap', 'raw') for e, v in zip(('lo', 'hi'), j['ci_' + who][k])]
ORD = [json.load(open(f)) for f in sorted(glob.glob(f'{OUT}/order_s[0-9].json'))]                                                           # order9.py: the first four orders have no learned part
for o, h in (('similarity', 'sim'), ('similarity, connected', 'con'), ('one step', 'one'), ('springs', 'spr'), ('trained springs', 'tra')):
    for w in ('best', 'one'):
        if ORD: v = np.mean([j['orders'][o][w] for j in (ORD if h == 'tra' else ORD[:1])], 0); [put(f'order.{h}.{w}.{k}', x) for k, x in zip(('s', 'c', 'd', 'mean'), (*v, v.mean()))]
if ORD: m = lambda o, w, J=ORD[:1]: np.mean([j['orders'][o][w] for j in J]); put('order.gain.spring', m('springs', 'best') - max(m(o, 'best') for o in ('similarity', 'similarity, connected', 'one step'))); put('order.gain.train', m('trained springs', 'best', ORD) - m('springs', 'best')); put('order.gain.train.one', m('trained springs', 'one', ORD) - m('springs', 'one'))
v = [official(q, 'all') for q in M['ours']]; all(x is not None for x in v) and (put('off.all.ours.ar.min', min(x[0] for x in v)), put('off.all.ours.ar.max', max(x[0] for x in v)))
if os.path.exists(f'{OUT}/click_told.json'):                                                                                        # click_ci.py: development sets, a click after an answer also says that this answer was wrong (one seed, 300 pokes a set)
    for key, e in json.load(open(f'{OUT}/click_told.json')).items():
        r, _, d_ = key.partition('/'); r in ('side', 'side_.3') and [ci('told' + ('.weak' if r != 'side' else '') + f'.{d_ or "all"}.{k}', (e['gain'][k - 1], (e['lo'][k - 1], e['hi'][k - 1]))) for k in (2, 3, 4, 5, 7, 10)]
if os.path.exists(f'{OUT}/stop137.json'):                                                                                           # pick137.py: DAVIS-345 split into frames of clips not developed on (new) and developed on (old)
    for key, e in json.load(open(f'{OUT}/stop137.json')).items():
        w, md = key.split('|'); w != 'all' and ([put(f'{w}137.{md}.{a}', v) for a, v in e['mean'].items()], [ci(f'{w}137.{md}.belief-{a}', (v[0], v[1:])) for a, v in e['diff'].items()])
RULE = lambda r: dict(smallest='s', middle='m', largest='l').get(r, r.lstrip('g'))
if os.path.exists(f'{OUT}/stop.json'):                                                                                              # pick_sum.py: who sets the stop; masks of other systems, chosen by different judges, test sets
    for key, e in {**json.load(open(f'{OUT}/stop.json')), **(json.load(open(f'{OUT}/stop_dec.json')) if os.path.exists(f'{OUT}/stop_dec.json') else {})}.items():      # stop_dec.json: the same sets and systems once more, with the mask decoder as a judge
        'dec' in e['mean'] and len(e['seeds'].get('dec', [0])) < 3 and MISS.add(f"stop {key}, decoder: {len(e['seeds'].get('dec', [0]))} of 3")
        st, md = key.split('|'); b = f"stop.{st}.{md.replace(':first', '').replace(':refined', '.ref')}"; [put(f'{b}.{a}', v) for a, v in e['mean'].items()]; put(f'{b}.fixed.name', RULE(e['fixed'])); put(f'{b}.n', f"{e['n']:,}".replace(',', '{,}')); 'belief' in e['seeds'] and len(e['seeds']['belief']) < 3 and MISS.add(f"stop {key}: {len(e['seeds']['belief'])} of 3")
        [put(f'{b}.{a}.sd', np.std(v, ddof=1)) for a, v in e['seeds'].items() if len(v) > 1]; [ci(f'{b}.{lead}-{a}', (v[0], v[1:])) for lead, d in e['diff'].items() for a, v in d.items()]
        if 'official' in e: [put(f'{b}.{a}.{m}', v[i]) for a, v in e['official'].items() for i, m in enumerate(('ar', 'miou'))]; [ci(f'{b}.{lead}-{a}.{m}', (v[i][0], v[i][1:])) for lead, d in e['official_diff'].items() for a, v in d.items() for i, m in enumerate(('ar', 'miou'))]; [put(f'{b}.fixed.{m}.name', RULE(e['official_fixed'][i])) for i, m in enumerate(('ar', 'miou'))]
if os.path.exists(f'{OUT}/buys.json'):                                                                                              # buys_sum.py: every decision of the belief against the simplest rule without one (.s: intervals that draw the seeds, too)
    for st, o in json.load(open(f'{OUT}/buys.json')).items():
        o['seeds'] < 3 and MISS.add(f"decisions {st}: {o['seeds']} of 3"); [put(f'buys.{st}.{k}', v) for k, v in o['mean'].items()]; [(ci(f'buys.{st}.{k}', (v[0], v[1:3])), ci(f'buys.{st}.{k}.s', (v[0], v[3:5]))) for k, v in o['diff'].items()]
    [put(f'read3ahead.{st}', -float(N[f'buys.{st}.read3.mean'])) for st in ('spelke_all', 'fbms_test', 'motion_test', 'davis345', 'cocopan') if f'buys.{st}.read3.mean' in N]        # the simple way of reading three replies, ahead of ours
if os.path.exists(f'{OUT}/pays.json'):                                                                                              # pays.py: the same for the masks of other systems
    for st, o in json.load(open(f'{OUT}/pays.json')).items(): [(ci(f'pays.{st}.{k}', (v[0], v[1:3])), ci(f'pays.{st}.{k}.s', (v[0], v[3:5]))) for k, v in o.items()]
RN = {'own': 'own', 'largest': 'largest', 'cheap': 'cues', 'best': 'best', 'ours alone': 'stop', 'oursJ alone': 'near', 'growth alone': 'growth', 'dec alone': 'dec', 'ours combined': 'stopcues', 'oursJ combined': 'nearcues', 'growth combined': 'growthcues', 'dec combined': 'deccues', 'otsu alone': 'otsu', 'otsu combined': 'otsucues'}
for md, fx in [(m, f) for m in ('sam_b', 'sam21_l', 'unsamv2', 'sam21_bp', 'unsamv2p') for f in ('', '_fixed')]:                                                                                          # pick_combo.py: the cues of the segmenter itself (confidence, area), alone and next to our stop
    if not os.path.exists(f'{OUT}/combo_{md}{fx}.json'): continue                                                                         # _fixed: exponents taken over unchanged; systems and sets that had never been looked at with these rules
    j = json.load(open(f'{OUT}/combo_{md}{fx}.json')); [(put(f'cmb.exp.{md}.{RN.get(k, RN.get(k + " combined", k))}.a', v[0], 1), put(f'cmb.exp.{md}.{RN.get(k, RN.get(k + " combined", k))}.g', v[1], 2 if k == 'cheap' else 1)) for k, v in j['exponents'].items()]
    for st, e in j['test'].items():
        b = f'cmb.{st}.{md}'; two = lambda k: '-'.join(RN[x] for x in k.split(' - ')); [(put(f'{b}.{RN[k]}', v['mean']), [put(f'{b}.{RN[k]}.{m}', x) for m, x in zip(('ar', 'miou'), v.get('official', ()))]) for k, v in e.items() if k in RN]
        [ci(f'{b}.{two(k)}', (v[0], v[1:])) for k, v in e['diff'].items()]; [ci(f'{b}.{two(k)}.{m}', (v[i][0], v[i][1:])) for k, v in e.get('official_diff', {}).items() for i, m in enumerate(('ar', 'miou'))]
if os.path.exists(f'{OUT}/combo_sum.json'):                                                                                         # combo_sum.py: over all pairs of system and set
    for g, o in json.load(open(f'{OUT}/combo_sum.json'))['summary'].items():
        put(f'cmbs.{g}.cells', str(o['cells'])); [([put(f"cmbs.{g}.{k.replace(' combined', '').replace(' - ', '-')}.{a}", str(v[a])) for a in ('pos', 'clear', 'harm', 'n') if a in v], [put(f"cmbs.{g}.{k.replace(' combined', '').replace(' - ', '-')}.{a}", v[a]) for a in ('mean', 'low', 'high') if a in v]) for k, v in o.items() if isinstance(v, dict)]
if os.path.exists(f'{OUT}/combo_sum.json'):
    c_ = json.load(open(f'{OUT}/combo_sum.json'))['cells']; up_ = {st: [v['diff']['ours combined - cheap'][0] > 0 for k, v in c_.items() if k.split('|')[1] == st] for st in {k.split('|')[1] for k in c_}}; WORD = 'zero one two three four five six seven eight nine ten eleven twelve'.split(); put('cmbs.sets.n', WORD[len(up_)]); put('cmbs.sets.allup', WORD[sum(all(v) for v in up_.values())])        # sets on which every system gains
if os.path.exists(f'{OUT}/combo_parts.json'):                                                                                       # combo_parts.py: PartImageNet in the third-cue table, parts and wholes apart
    for md, e in json.load(open(f'{OUT}/combo_parts.json')).items():
        for kind, x in e.items(): [ci(f"cmbp.{md}.{kind}.{k.split()[0]}", (v[0], v[1:])) for k, v in x['diff'].items() if k.endswith('combined - cheap')]
for md in ('sam_b', 'sam21_l'):                                                                                                     # refit_combo.py: the score head of SAM fitted again to our labels of motion
    f_ = f'{OUT}/refitcombo_{md}.json'
    if not os.path.exists(f_): continue
    e_ = json.load(open(f_)); b_ = f'rf.{md}'; RK = {'own': 'own', 'cheap': 'cheap', 'refit': 'refit', 'refitcues': 'refitcues', 'ours alone': 'oursalone', 'ours': 'ours', 'oursrefit': 'oursrefit', 'best': 'best'}
    [put(f'{b_}.dev.{RK[k]}', float(np.mean([e_['dev'][st][k] for st in e_['dev']]))) for k in RK]; put(f'{b_}.kind', e_['kind']); [put(f'{b_}.exp.{k}.{i}', v[i], 2) for k, v in e_['exponents'].items() for i in (0, 1)]
    T_ = e_['test']; val_ = {st: {k: (v['official'][1] if 'official' in v else v['mean']) for k, v in x.items() if isinstance(v, dict) and 'mean' in v} for st, x in T_.items()}
    dif_ = {st: {k: (x['official_diff'][k][1] if 'official_diff' in x else v) for k, v in x['diff'].items()} for st, x in T_.items()}
    for st in T_: [put(f'{b_}.{st}.{RK[k]}', v) for k, v in val_[st].items()]; [ci(f"{b_}.{st}.{'-'.join(RK[y] for y in k.split(' - '))}", (v[0], v[1:])) for k, v in dif_[st].items()]
    [put(f'{b_}.{st}.refitlead', -dif_[st]['ours alone - refit'][0], 2) for st in T_ if 'ours alone - refit' in dif_[st]]                 # the head alone minus our stop alone, two digits (a prediction said: at least 2 on DAVIS)
    if len(T_) == 9: [put(f'{b_}.mean.{RK[k]}', float(np.mean([val_[st][k] for st in T_]))) for k in RK]
    for k in dif_[next(iter(T_))]:
        d_ = [dif_[st][k] for st in T_]; kk = '-'.join(RK[y] for y in k.split(' - ')); put(f'{b_}.{kk}.n', str(len(d_))); put(f'{b_}.{kk}.pos', str(sum(x[0] > 0 for x in d_))); put(f'{b_}.{kk}.clear', str(sum(x[1] > 0 for x in d_))); put(f'{b_}.{kk}.harm', str(sum(x[2] < 0 for x in d_)))
        put(f'{b_}.{kk}.mean', float(np.mean([x[0] for x in d_]))); put(f'{b_}.{kk}.plus', f"{np.mean([x[0] for x in d_]):+.1f}")
if os.path.exists(f'{OUT}/combo_split.json'):                                                                                       # combo_split.py: SpelkeBench, images we developed on (dev) and the others (new)
    for key, e in json.load(open(f'{OUT}/combo_split.json')).items():
        md, w = key.split('|'); b = f'cmb.spelke_{w}.{md}'; [put(f'{b}.{RN[k]}.{m}', x) for k, v in e['official'].items() if k in RN for m, x in zip(('ar', 'miou'), v)]; [ci(f"{b}.{'-'.join(RN[x] for x in k.split(' - '))}.{m}", (v[i][0], v[i][1:])) for k, v in e['diff'].items() for i, m in enumerate(('ar', 'miou'))]
'off.all.ours.ar' in N and (put('gap7b.ar', 54.1 - float(N['off.all.ours.ar'])), put('gap7b.miou', 68.1 - float(N['off.all.ours.miou'])))
'off.all.ours.ar' in N and 'stop.spelke_all.unsamv2.own.ar' in N and put('gap.unsamv2.ar', float(N['stop.spelke_all.unsamv2.own.ar']) - float(N['off.all.ours.ar'])); 'cmb.spelke_all.sam21_l.cues.ar' in N and put('gap.sam21cues.ar', float(N['cmb.spelke_all.sam21_l.cues.ar']) - float(N['off.all.ours.ar']))   # UnSAMv2's own choice minus LIGH, SpelkeBench AR, as the two tables print them                                                   # SpelkeNet 7B as published
if os.path.exists(f'{OUT}/classic.json'):                                                                                           # classic_sum.py: classical stops of the untrained chain; LIGH minus each of them
    for st, e in json.load(open(f'{OUT}/classic.json')).items():
        sx = ('.ar', '.miou') if st == 'spelke_all' else ('',); [put(f'cls.{st}.{r}{x}', v[i]) for r, v in e['mean'].items() for i, x in enumerate(sx)]; [ci(f'cls.{st}.ligh-{r}{x}', (v[i][0], v[i][1:])) for r, v in e['diff'].items() for i, x in enumerate(sx)]
cot_ = {}
for md in ('sam_b', 'sam21_l', 'unsamv2', 'sam21_bp', 'unsamv2p'):                                                                  # pick_combo.py with Otsu's stop of the untrained chain as the third cue
    if not os.path.exists(f'{OUT}/otsu_combo_{md}.json'): continue
    for st, e in json.load(open(f'{OUT}/otsu_combo_{md}.json'))['test'].items():
        o_ = 'official_diff' in e; b = f'cmb.{st}.{md}'; v = e['otsu combined']; put(f'{b}.otsucues', v['mean']); [put(f'{b}.otsucues.{m}', x) for m, x in zip(('ar', 'miou'), v.get('official', ()))]
        for k, nm in (('otsu combined - cheap', 'otsucues-cues'), ('ours combined - otsu combined', 'stopcues-otsucues'), ('growth combined - cheap', None), ('ours combined - cheap', None)):
            q = e['official_diff'][k][1] if o_ else e['diff'][k]; cot_.setdefault(k, []).append(q); nm and ci(f'{b}.{nm}' + ('.miou' if o_ else ''), (q[0], q[1:]))
if cot_: [put(f'cot.{nm}', np.mean([q[0] for q in cot_[k]])) for k, nm in (('otsu combined - cheap', 'otsu'), ('growth combined - cheap', 'level'), ('ours combined - cheap', 'stop'), ('ours combined - otsu combined', 'lead'))]; put('cot.n', str(len(cot_['ours combined - otsu combined']))); put('cot.lead.pos', str(sum(q[0] > 0 for q in cot_['ours combined - otsu combined']))); put('cot.lead.clear', str(sum(q[1] > 0 for q in cot_['ours combined - otsu combined'])))
if os.path.exists(f'{OUT}/stop_area.json'):                                                                                         # pick_area.py: the same choice by areas alone, without the picture (size, mean) or without the places (nest)
    for key, e in json.load(open(f'{OUT}/stop_area.json')).items():
        st, md = key.split('|'); b = f"area.{st}.{md.replace(':first', '').replace(':refined', '.ref')}"; [put(f'{b}.{a}', v) for a, v in e['mean'].items()]; put(f'{b}.target', 100 * e['target'], 0); e['seeds'] < 3 and MISS.add(f"area {key}: {e['seeds']} of 3"); [ci(f'{b}.belief-{a}', (v[0], v[1:])) for a, v in e['diff'].items()]
        if 'official' in e: [put(f'{b}.{a}.{m}', v[i]) for a, v in e['official'].items() for i, m in enumerate(('ar', 'miou'))]; [ci(f'{b}.belief-{a}.{m}', (v[i][0], v[i][1:])) for a, v in e['official_diff'].items() for i, m in enumerate(('ar', 'miou'))]
if os.path.exists(f'{OUT}/decask.json'):                                                                                              # decask_sum.py: the decision rules on the twelve masks of the mask decoder, development sets
    q = json.load(open(f'{OUT}/decask.json')); q['seeds'] < 3 and MISS.add(f"decision rules on the decoder's masks: {q['seeds']} of 3"); nm_ = lambda k: k.replace('set_', '').replace('q_', '')
    [put(f'dask.mean.{nm_(k)}.{i + (k[:3] == "set")}', x) for k, v in q['mean'].items() for i, x in enumerate(v)]; [put(f'dask.{s}.{nm_(k)}.{i + (k[:3] == "set")}', x) for s, o in q['sets'].items() for k, v in o['mean'].items() for i, x in enumerate(v)]
    [ci(f'dask.{s}.diff.{k}', (v[0], v[1:])) for s, o in q['sets'].items() for k, v in o['diff'].items()]; put('dask.nest', np.mean([o['nest'] for o in q['sets'].values()]), 0)
if os.path.exists(f'{OUT}/nestmask.json'): [(put(f"nm.{k.replace('|', '.')}", v['inside'], 0), put(f"nm.{k.replace('|', '.')}.lo", v['ci'][0], 0), put(f"nm.{k.replace('|', '.')}.hi", v['ci'][1], 0)) for k, v in json.load(open(f'{OUT}/nestmask.json')).items()]     # nestmask.py: masks of one click that differ and lie inside one another
if os.path.exists(f'{OUT}/askmask.json'):                                                                                            # askmask_json.py: yes/no questions about the masks of another system, with our belief
    for key, e in json.load(open(f'{OUT}/askmask.json')).items():
        st, md = key.split('|'); b = f"askm.{st}.{dict(unsamv20='unsamv2', unsamv210='unsamv2.ref', sam21_l0='sam21_l', sam_b0='sam_b').get(md, md)}"; put(f'{b}.n', f"{e['n']:,}".replace(',', '{,}')); e['seeds'] < 3 and MISS.add(f"questions {key}: {e['seeds']} of 3")
        [put(f'{b}.{w}.{i}', x) for w, v in e['mean'].items() for i, x in enumerate(v)]; [ci(f'{b}.cut-{w}.{i}', (v[0], v[1:])) for w, d in e['diff'].items() for i, v in enumerate(d)]; [ci(f'{b}.gain.{i}', (v[0], v[1:])) for i, v in enumerate(e['gain']) if i]
if os.path.exists(f'{OUT}/decpick.json'):                                                                                            # decpick_rule.py: the mask decoder draws, LIGH stops (per-poke IoU; four test sets, three seeds)
    q = json.load(open(f'{OUT}/decpick.json')); len(q['all']['seeds']) < 3 and MISS.add(f"decoder draws, LIGH stops: {len(q['all']['seeds'])} of 3")
    for st, e in q.items(): [put(f'dpk.{st}.{a}', v) for a, v in e['mean'].items()]; [ci(f'dpk.{st}.{k}', (v[0], v[1:])) for k, v in e['diff'].items()]
if os.path.exists(f'{OUT}/decpick_off.json'):                                                                                        # decpick_off.py: the same on SpelkeBench with the official AR and mIoU
    q = json.load(open(f'{OUT}/decpick_off.json')); len(q['seeds']) < 3 and MISS.add(f"decoder draws, LIGH stops, SpelkeBench: {len(q['seeds'])} of 3")
    [put(f'dpko.{a}.{m}', v[i]) for a, v in q['mean'].items() for i, m in enumerate(('ar', 'miou'))]; [ci(f'dpko.{k}.{m}', (v[i][0], v[i][1:])) for k, v in q['diff'].items() for i, m in enumerate(('ar', 'miou'))]
if os.path.exists(f'{OUT}/seeds10.json'):                                                                                            # seeds10.py: LIGH over all seeds of the locked recipe
    q = json.load(open(f'{OUT}/seeds10.json')); WORD = 'zero one two three four five six seven eight nine ten'.split(); put('s10.n', str(len(q['seeds']))); put('s10.word', WORD[len(q['seeds'])])
    for m, e in q['spelke'].items(): [put(f's10.{m}.{k}', e[k]) for k in ('mean', 'sd', 'min', 'max', 'lo', 'hi')]; put(f's10.{m}.sd2', e['sd'], 2)
    put('s10.ar.reach541', str(q['spelke']['ar']['reach_54.1'])); put('s10.ar.reach525', str(q['spelke']['ar']['reach_52.5'])); pm = [(i, v) for i, v in enumerate(q['spelke']['ar']['per_seed']) if v < 52.5 <= round(v, 1)]; pm and (put('s10.ar.miss525.seed', str(pm[0][0])), put('s10.ar.miss525', pm[0][1], 2))   # a seed printed as 52.5 that is below it
    for st, e in q['other'].items(): [put(f's10.{st}.{k}', e[k]) for k in ('mean', 'sd', 'min', 'max', 'lo', 'hi') if k in e]
    put('s10.gap7b.ar', 54.1 - q['spelke']['ar']['mean']); put('s10.gap7b.miou', 68.1 - q['spelke']['miou']['mean'])          # SpelkeNet 7B as published, minus the mean of all seeds
if os.path.exists(f'{OUT}/seeds10_combo.json'):                                                                                      # seeds10_combo.py: all seeds as choosers of other systems' masks (frozen exponents)
    q = json.load(open(f'{OUT}/seeds10_combo.json')); PN = {'ours alone - own': 'stop', 'ours combined - cheap': 'stopcues'}
    for key, e in q.items():
        b = 's10c.all' if key == 'all' else 's10c.' + key.replace('|', '.')
        for k, x in e.items():
            if key == 'all': [put(f'{b}.{PN[k]}.{y}', str(x[z]) if isinstance(x[z], int) else x[z]) for y, z in (('mean', 'mean'), ('cells', 'cells'), ('clear', 'clear'), ('harm', 'harm'), ('allpos', 'all_seeds_positive'), ('minseed', 'min_seed'))]
            else: [put(f'{b}.{PN[k]}.{y}', x[y]) for y in ('mean', 'lo', 'hi', 'min', 'sd')]; put(f'{b}.{PN[k]}.positive', str(x['positive'])); put(f'{b}.{PN[k]}.seeds', str(x['seeds']))
g_ = lambda k: float(N[k])                                                                                                                # numbers about several systems or backbones at once, for the text
if all(f'bb.{b}.mean' in N and f'bb.{b}.rule' in N for b in ('dinov2_s', 'tips_b', 'pe_s', 'dinov3_s')) and 'bb.dinov3_sp.rule' in N:
    l_, r_ = [np.array([g_(f'bb.{b}.{k}') for b in ('dinov2_s', 'tips_b', 'pe_s', 'dinov3_s')] + [g_(e)]) for k, e in (('mean', 'abl.one.full.mean'), ('rule', 'bb.dinov3_sp.rule'))]; put('bb.gain.lo', (l_ - r_).min()); put('bb.gain.hi', (l_ - r_).max()); put('bb.spread.ours', np.ptp(l_)); put('bb.spread.plain', np.ptp(r_))
if 'diff.dec.one.motion_test.mean' in N: put('decgap.motion', -g_('diff.dec.one.motion_test.mean'))   # how much better the decoder is on held-out motion, as a positive number
if all(f'stop.motion_test.{m}.belief-dec.mean' in N for m in ('sam_b', 'sam21_l', 'unsamv2')): put('stop.motion_test.decahead', max(-g_(f'stop.motion_test.{m}.belief-dec.mean') for m in ('sam_b', 'sam21_l', 'unsamv2')))
if all(f'askm.{s}.{m}.cut-flat.3.mean' in N for s in ('spelke_all', 'fbms_test', 'davis345', 'cocopan') for m in ('unsamv2', 'sam21_l')):
    put('askm.flatahead.max', max(-g_(f'askm.{s}.{m}.cut-flat.3.mean') for s in ('spelke_all', 'fbms_test', 'davis345') for m in ('unsamv2', 'sam21_l'))); [put(f'askm.flatahead.coco.{m}', -g_(f'askm.cocopan.{m}.cut-flat.3.mean')) for m in ('unsamv2', 'sam21_l')]; [put(f'askm.ahead.{w}.{s}', -g_(f'askm.{s}.sam21_l.cut-{w}.3.mean')) for w in ('half', 'random') for s in ('spelke_all', 'cocopan')]
if os.path.exists(f'{OUT}/combo_sum.json'):                                                                                         # the third cue without held-out motion, whose labels are of the kind we train on
    c7 = json.load(open(f'{OUT}/combo_sum.json'))['cells']
    for g7, p7 in (('nomotion', lambda v: True), ('fresh_nomotion', lambda v: v['fresh'])):
        for n7 in ('ours', 'dec', 'otsu'): x7 = [v['diff'][f'{n7} combined - cheap'][0] for k, v in c7.items() if k.split('|')[1] != 'motion_test' and p7(v)]; put(f'cmbs.{g7}.{n7}.mean', sum(x7) / len(x7)); put(f'cmbs.{g7}.{n7}.n', str(len(x7)))
if os.path.exists(f'{OUT}/combo_seeds.json'):                                                                                       # combo_seeds.py: the third cue with seeds and images drawn again
    j7 = json.load(open(f'{OUT}/combo_seeds.json'))
    for g7, e7 in j7['summary'].items():
        for p7, n7 in (('ours combined - cheap', 'ours'), ('dec combined - cheap', 'dec'), ('ours combined - dec combined', 'ours-dec')): [put(f'cmbseed.{g7}.{n7}.{a}', e7[p7][a]) for a in ('mean', 'lo', 'hi')]; [put(f'cmbseed.{g7}.{n7}.{a}', str(e7[p7][a])) for a in ('clear', 'harm', 'n')]
    for g7, p7 in (('all', lambda v: True), ('fresh', lambda v: v['fresh'])): put(f'cmbseed.{g7}.ours.kept', str(sum(v['image_only'][0] > 0 and v['ours combined - cheap'][1] > 0 for v in j7['cells'].values() if p7(v)))); put(f'cmbseed.{g7}.ours.new', str(sum(v['image_only'][0] <= 0 < v['ours combined - cheap'][1] for v in j7['cells'].values() if p7(v))))
if os.path.exists(f'{OUT}/third_ex.json'):                                                                                        # fig_third.py: SAM 2.1 on the 400 SpelkeBench images not developed on, seed 0: where Q |A|^g and Eq. 8 pick different masks
    j8 = json.load(open(f'{OUT}/third_ex.json')); [put(f'thex.{k}', j8[k], 0) for k in ('dis_pct', 'better_pct', 'worse_pct', 'dis_mean')]; put('thex.n', f"{j8['fresh']:,}".replace(',', '{,}')); put('thex.dis', str(j8['dis'])); put('thex.shown', str(j8['shown'])); put('thex.shown_better', str(j8['shown_better']))
if os.path.exists(f'{OUT}/third_ex_seeds.json'):                                                                                  # third_seeds.py: the same counts for every seed
    j9 = json.load(open(f'{OUT}/third_ex_seeds.json')); r9 = j9['range']; assert len(j9['seeds']) == 10 and len(set(j9['rank_seed0'].values())) == 1; put('thex.s10.dis.lo', str(r9['dis'][0])); put('thex.s10.dis.hi', str(r9['dis'][1])); [put(f'thex.s10.{n}.{e}', r9[k][i], 0) for n, k in (('better', 'better_pct'), ('gain', 'dis_mean')) for i, e in enumerate(('lo', 'hi'))]; put('thex.s10.rank', str(j9['rank_seed0']['better_pct']))
'cls.cocopan.ligh-level.mean' in N and (put('cls.cocopan.behind.level', -g_('cls.cocopan.ligh-level.mean')), put('cls.cocopan.behind.otsu', -g_('cls.cocopan.ligh-otsu.mean')))   # how far LIGH is behind untrained growth on COCO, as positive numbers
MISS and print('FEWER SEEDS THAN THREE:', *sorted(MISS), sep='\n   '); assert not (MISS and os.environ.get('FINAL')), 'FINAL=1: nothing written, seeds are missing'
P = os.environ.get('NUMBERS', ROOT + '/paper/numbers.tex'); os.path.isdir(os.path.dirname(P)) and open(P, 'w').write('% written by so_lieu9.py from the result files; do not edit\n' + ''.join(f'\\expandafter\\def\\csname n@{k}\\endcsname{{{v}}}\n' for k, v in sorted(N.items()))); P = ROOT + '/report/so_lieu.tex'; os.path.isdir(os.path.dirname(P)) and open(P, 'w').write('% ghi boi so_lieu9.py tu cac tep ket qua; khong sua tay\n' + ''.join('\\expandafter\\def\\csname so@' + k + '\\endcsname{' + re.sub(r'(\d)\.(\d)', r'\1{,}\2', v.replace('{,}', '\x00')).replace('\x00', '.') + '}\n' for k, v in sorted(N.items())))   # Vietnamese: decimal comma, thousands point (the English file writes thousands as {,})
print(len(N), 'numbers'); [print(' ', k, v) for k, v in sorted(N.items())]
