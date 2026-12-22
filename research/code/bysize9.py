"""COCO panoptic by the size of the segment: area of every scored segment, then the mean of the first answer and of the best of 6 in five classes, for every system that is scored; the first answer also apart for
things and stuff, and their difference at equal size (the differences inside the classes, weighted by the number of segments of the class; interval from 2,000 bootstrap samples of whole images).
usage: bysize9.py S OUT.json TAG...      (first call writes the areas to OUT_areas.npy)"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import HERE, ROOT, BIG
import sys, os, json, glob, re, numpy as np; S, out = sys.argv[1:3]; tags = sys.argv[3:]; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); D = BIG + '/sealed'; f = out.replace('.json', '_areas.npy')
if not os.path.exists(f):
    import cocopan; I, im, M, _, G = cocopan.load(S, 400); np.save(f, np.array([M[j].mean() for j in range(len(M))]))
A = np.load(f); B = [0, .002, .01, .05, .2, 1.01]; NM = ['below 0.2 %', '0.2 to 1 %', '1 to 5 %', '5 to 20 %', 'above 20 %']; b = np.digitize(A, B) - 1; R = dict(n=np.bincount(b, minlength=5).tolist(), classes=NM); print('segments', len(A), dict(zip(NM, R['n'])))


def gap(x, thing, cls):
    """things minus stuff inside the classes, weighted by the size of the classes; classes without one of the two are left out"""
    n = np.array([np.bincount(cls[thing == t], minlength=5) for t in (True, False)]); s = np.array([np.bincount(cls[thing == t], x[thing == t], minlength=5) for t in (True, False)]); ok = (n > 0).all(0); d = s[0, ok] / n[0, ok] - s[1, ok] / n[1, ok]; w = n.sum(0)[ok]; return 100 * float((d * w).sum() / w.sum())


def boot(x, thing, cls, img, n=2000):
    u, k = np.unique(img, return_inverse=True); rows = np.split(np.argsort(k, kind='stable'), np.cumsum(np.bincount(k))[:-1]); g = np.random.default_rng(0); o = []
    for _ in range(n): j = np.concatenate([rows[i] for i in g.integers(0, len(u), len(u))]); o.append((gap(x[j], thing[j], cls[j]), 100 * (x[j][thing[j]].mean() - x[j][~thing[j]].mean())))
    return np.percentile(o, [2.5, 97.5], axis=0).T.tolist()


KEEP = {}
for t in tags:
    p = sorted(glob.glob(f'{D}/one_cocopan_{t}_p*.npz'), key=lambda x: int(re.search(r'_p(\d+)\.npz', x)[1])); n = len(p)
    if not n: continue
    Z = [np.load(x) for x in p]; r = np.zeros((len(A), Z[0]['R'].shape[1])); ok = np.zeros(len(A), bool); G = np.empty(len(A), 'U20')
    for z in Z: r[z['js']] = z['R']; ok[z['js']] = True; G[z['js']] = z['group']
    if not ok.all(): print(t, 'not complete'); continue
    th = np.char.startswith(G, 'thing'); img = np.array([q.split('/')[1] for q in G]); R['things'] = np.bincount(b[th], minlength=5).tolist(); R['stuffs'] = np.bincount(b[~th], minlength=5).tolist(); KEEP[t] = (r[:, 1], th, img)
    R[t] = dict(first=[100 * r[b == i, 1].mean() for i in range(5)], best6=[100 * r[b == i, 6].mean() for i in range(5)], value=[100 * r[b == i, -1].mean() for i in range(5)], thing=[100 * r[(b == i) & th, 1].mean() for i in range(5)], stuff=[100 * r[(b == i) & ~th, 1].mean() for i in range(5)], gap=gap(r[:, 1], th, b), gap6=gap(r[:, 6], th, b), raw=100 * float(r[th, 1].mean() - r[~th, 1].mean())); print(t, {k: np.round(v, 1).tolist() for k, v in R[t].items()})
for who, T in (('ours', [t for t in tags if t.startswith('final')]), ('dec', [t for t in tags if t.startswith('dec')]), ('rule', ['rule']), ('sam', ['sam_b'])):              # intervals, after the mean over the seeds
    T = [t for t in T if t in KEEP]
    if T: x = np.mean([KEEP[t][0] for t in T], 0); R['ci_' + who] = dict(zip(('gap', 'raw'), boot(x, KEEP[T[0]][1], b, KEEP[T[0]][2]))); print(who, {k: np.round(v, 1).tolist() for k, v in R['ci_' + who].items()})
print('things', R.get('things'), 'stuff', R.get('stuffs')); json.dump(R, open(out, 'w'), indent=1)
