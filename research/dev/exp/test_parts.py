"""Collects every result file into paper/numbers.tex: \\n{key} in the text prints the value. Missing files are simply left out (the text then shows the key in red).
usage: so_lieu9.py S   (written to ligh_iccv2027/paper/numbers.tex; also prints the keys)"""
import sys, os, json, glob, re, numpy as np; S = sys.argv[1]; R5 = S + '/r5/cpu'; OUT = '<LIGH_BIG>/out'; L = '<LIGH_BIG>/log'; N = {}; rng = np.random.default_rng(0)


def parts(pat, *keys):
    """a result that was computed in n parts (part i holds the objects i, i + n, i + 2 n, ...) -> its arrays in the order of the objects; None if there is none"""
    f = {int(re.search(r'_p(\d+)\.npz$', x)[1]): x for x in glob.glob(f'{R5}/{pat}_p*.npz') + glob.glob(f'<LIGH_BIG>/sealed/{pat}_p*.npz')}; n = len(f)
    if not n: return None
    assert sorted(f) == list(range(n)), f'{pat}: part missing'; z = [np.load(f[i], allow_pickle=True) for i in range(n)]; out = {}
    for k in keys or z[0].files:
        if k not in z[0].files: continue
        v = [q[k] for q in z]; a = np.empty((sum(map(len, v)),) + v[0].shape[1:], np.result_type(*v)); assert all(len(a[i::n]) == len(q) for i, q in enumerate(v)), f'{pat}: the parts do not belong together'
        for i, q in enumerate(v): a[i::n] = q
        out[k] = a
    return out


def put(k, v, d=1): N[k] = v if isinstance(v, str) else f'{v:.{d}f}'
def boot(x, g=None, n=2000):
    """95 % interval of a mean; g: resample whole groups"""
    x = np.asarray(x, float)
    if g is None: b = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    else:
        u, i = np.unique(g, return_inverse=True); s = np.bincount(i, x); c = np.bincount(i).astype(float); j = rng.integers(0, len(u), (n, len(u))); b = s[j].sum(1) / c[j].sum(1)
    return np.percentile(b, [2.5, 97.5])


def seeds(fn, tags):
    v = [fn(t) for t in tags]; v = [x for x in v if x is not None]; 0 < len(v) < len(tags) and print('SEED MISSING:', tags, 'only', len(v)); return (np.mean(v, 0), np.std(v, 0, ddof=1) if len(v) > 1 else None, len(v)) if v else None


def official(tag, which='all'):
    p = parts(f'off_{which}_{tag}', 'A', 'key')
    if p: return p['A'].mean(0) * 100
    p = parts(f'off_all_{tag}', 'A', 'key')
    if which == 'all' or not p: return None
    A, k = p['A'], p['key']; z = np.load(f'{S}/r5/spelke_split.npz'); dev = set(z['key'][z['dev']].tolist()); j = np.array([(q in dev) == (which == 'dev') for q in k.tolist()]); assert len(k) == 547 and j.sum() == {'dev': 147, 'test': 400}[which]; return A[j].mean(0) * 100


def one(st, tag, kind=''):
    p = parts(f'one_{st}_{tag}')
    if not p: return None
    R, g = p['R'], p['group'].astype(str); k = np.array([q.startswith(kind) for q in g]); R, g = R[k], g[k]
    if st.startswith(('fbms', 'motion')): return np.mean([R[g == c].mean(0) for c in np.unique(g)], 0) * 100                                # mean within a clip, then over clips
    return R.mean(0) * 100


def asked(st, tag, way):
    """IoU after 0, 1, 2, .. questions (or answers, or clicks), mean within a clip first for the motion set; way 'yes' / 'true': predicted and real share of replies that are yes"""
    p = parts(f'ask_{st}_{tag}')
    if not p: return None
    g = p['group']
    if way in ('yes', 'true'): return p['Y'][..., 0 if way == 'yes' else 1].mean(0)
    if way not in p: return None
    r = 100 * p[way]; return np.mean([r[g == c].mean(0) for c in np.unique(g)], 0) if st.startswith('motion') else r.mean(0)


def read_belief(tags):
    """belief9.py: development sets, chain of the trusted look, mean over seeds"""
    v = [json.load(open(f)) for t in tags for f in [f'{OUT}/belief_{t}.json'] if os.path.exists(f)]
    if not v: return
    for s, st in zip('scd', ('spelke_dev', 'coco_dev', 'davis_train')):
        m = lambda k: np.mean([x[st][k] for x in v], 0); put(f'bel.gap.{s}', 100 * m('gap_true'), 2); put(f'bel.gapq.{s}', 100 * m('gap_pred'), 2); put(f'bel.loses.{s}', m('chain_loses'), 3); put(f'bel.missing.{s}', m('mass_missing'), 3); put(f'bel.support.{s}', m('support'), 0)
        for k, a in (('exact', 'exact'), ('gain', 'gain'), ('overlap', 'overlap')): [put(f'set.{a}.{s}.{i + 1}', x) for i, x in enumerate(m(k))]
        for k, a in (('ask, value', 'value'), ('ask, halving', 'half'), ('ask, random', 'random'), ('ask, value, updates', 'updates')): [put(f'askchain.{a}.{s}.{i}', x) for i, x in enumerate(m(k))]
    for k, w in (('gap', 'gap_true'), ('gapq', 'gap_pred')): x = [np.mean([y[st][w] for y in v]) for st in ('spelke_dev', 'coco_dev', 'davis_train')]; put(f'bel.{k}.lo', 100 * min(x), 2); put(f'bel.{k}.hi', 100 * max(x), 2)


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
    if pat.startswith(('one_fbms', 'one_motion')): x = np.array([x[g == c].mean() for c in np.unique(g)]); g = None
    return x.mean(), boot(x, g)



for pat in ('one_cocopan_dev_sharp0',):
    p = parts(pat); print(pat, {k: v.shape for k, v in p.items()}, 'in order:', np.array_equal(p['js'], np.arange(len(p['js']))))
M = dict(ours=['sharp0'])
print('mean', one('cocopan_dev', 'sharp0'), one('cocopan_dev', 'sharp0', 'thing')); print(interval('one_cocopan_dev', ['sharp0'], 1), interval('one_cocopan_dev', ['sharp0'], 1, kind='stuff'))
for st in ('spelke_dev', 'davis_train'): print(st, asked(st, 'hull', 'cut'), asked(st, 'hull', 'yes'), np.array_equal(parts(f'ask_{st}_hull')['idx'], np.arange(len(parts(f'ask_{st}_hull')['idx']))))
