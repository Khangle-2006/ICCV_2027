"""One click, two true answers (pinpairs.py): means after 0..3 replies over both truths, for the parts and for the wholes, with 95 % intervals over images; seeds averaged.
usage: two_sum.py DIR STEM OUT.json TAG[,TAG2..]        files DIR/ask_STEM_TAG_p*.npz; optional SAM=FILE.npz of samask.py on the same pairs"""
import sys, os, glob, json, numpy as np; D, stem, out, tags = sys.argv[1:4] + [sys.argv[4].split(',')]; W = ('cut', 'mid', 'random', 'user', 'set')


def get(tag):
    F = [np.load(f, allow_pickle=True) for f in sorted(glob.glob(f'{D}/ask_{stem}_{tag}_p*.npz'))]
    if not F: return None
    R = {k: np.concatenate([f[k] for f in F]) for k in W + ('Y', 'idx', 'group')}; o = R['idx'].argsort(); R = {k: v[o] for k, v in R.items()}; assert (R['idx'] == np.arange(len(o))).all() and len(o) % 2 == 0, (tag, len(o), 'parts are missing'); return R


def ci(x, n=4000):
    """x: pairs x ... -> mean, low, high in percent; the pairs (one per image) are drawn again"""
    r = np.random.default_rng(0).integers(len(x), size=(n, len(x))); m = x[r].mean(1); return np.stack([100 * x.mean(0), *(100 * np.quantile(m, (.025, .975), axis=0))], -1).round(2).tolist()


L = [x for x in map(get, tags) if x]; assert L, 'no files'; n = len(L[0]['idx']) // 2; J = dict(n=n, seeds=len(L)); P = {w: np.mean([x[w] for x in L], 0).reshape(n, 2, -1) for w in W}                # pairs x (part, whole) x replies
for w in W: J[w] = dict(both=ci(P[w].mean(1)), part=ci(P[w][:, 0]), whole=ci(P[w][:, 1]), better=ci(P[w].max(1)), worse=ci(P[w].min(1)))
for w in W[1:]: J['cut-' + w] = dict(both=ci((P['cut'] - P[w]).mean(1)), part=ci((P['cut'] - P[w])[:, 0]), whole=ci((P['cut'] - P[w])[:, 1]))
Y = np.mean([x['Y'] for x in L], 0).reshape(n, 2, 3, -1); J['yes'] = [dict(believed=round(float(Y[:, :, t, 0].mean()), 3), part=round(float(Y[:, 0, t, 1].mean()), 3), whole=round(float(Y[:, 1, t, 1].mean()), 3)) for t in range(3)]                # the same click and the same belief, so the first question is the same for both truths
same = [np.abs(x['cut'].reshape(n, 2, -1)[:, :, 0] - x['set'].reshape(n, 2, -1)[:, :, 0]).max() for x in L]; split = np.mean([(x['Y'].reshape(n, 2, 3, -1)[:, 0, 0, 1] != x['Y'].reshape(n, 2, 3, -1)[:, 1, 0, 1]) for x in L]); J['separates'] = round(100 * float(split), 1)                # share of pairs whose first question has a different reply for the two truths
if os.environ.get('SAM'):
    f = np.load(os.environ['SAM'], allow_pickle=True); o = f['idx'].argsort(); J['sam'] = {k: dict(both=ci(f[k][o].reshape(n, 2, -1).mean(1)), part=ci(f[k][o].reshape(n, 2, -1)[:, 0]), whole=ci(f[k][o].reshape(n, 2, -1)[:, 1])) for k in f.files if f[k].ndim == 2 and len(f[k]) == 2 * n and f[k].dtype.kind == 'f'}
json.dump(J, open(out, 'w'), indent=1); g = lambda r: ' '.join(f'{v[0]:.1f}' for v in r); h = lambda r: ' | '.join(f'{v[0]:+.1f} [{v[1]:+.1f}, {v[2]:+.1f}]' for v in r[1:])
print(f'{n} pairs, {len(L)} seeds; the first question separates the two truths in {J["separates"]} % of the pairs; largest difference of the first answers {max(same):.4f}'); [print(f'  {w:7s} both {g(J[w]["both"])} | part {g(J[w]["part"])} | whole {g(J[w]["whole"])}') for w in W]; [print(f'  cut - {w:7s} {h(J["cut-" + w]["both"])}') for w in W[1:]]; print('  yes', J['yes'])
if 'sam' in J: [print(f'  SAM {k:14s} both {g(v["both"])} | part {g(v["part"])} | whole {g(v["whole"])}') for k, v in J['sam'].items()]
