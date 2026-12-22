"""The first two propositions, by enumeration.  (1) nested candidates on up to 9 tokens, random probabilities, alpha + beta >= 1: the best of ALL masks is a candidate, and for alpha, beta > 0 nothing else reaches it;
with alpha + beta < 1 another mask is sometimes better.  (2) the constructions for the cut of the average at any level and for Otsu's rule, with whole numbers of pixels."""
import itertools, numpy as np; rng = np.random.default_rng(0)
def score(i, a, t, al, be): return i / (i + al * (a - i) + be * (t - i))
def best(N, t, p, al, be):
    """all masks of N tokens; candidate j = the first t[j] tokens -> best value over all masks, over candidates, number of masks that are no candidate and reach the maximum"""
    M = ((np.arange(1, 2 ** N)[:, None] >> np.arange(N)) & 1).astype(bool); a = M.sum(1); v = sum(q * score(M[:, :s].sum(1), a, s, al, be) for q, s in zip(p, t)); cand = np.array([bool(m[:k].all()) and k in t for m, k in zip(M, a)]); return v.max(), v[cand].max(), int((v[~cand] > v.max() - 1e-12).sum())
bad = tie = n = 0
for _ in range(1500):
    N = int(rng.integers(3, 10)); m = int(rng.integers(2, min(N, 5) + 1)); t = np.sort(rng.choice(np.arange(1, N + 1), m, replace=False)); p = rng.dirichlet(np.ones(m)); al = rng.uniform(.02, 1.6); be = rng.uniform(max(.02, 1 - al), 2.); x, y, k = best(N, t.tolist(), p, al, be); bad += y < x - 1e-12; tie += k > 0; n += 1
print(f'alpha + beta >= 1: {n} beliefs, a mask outside the candidates is better in {bad}, as good in {tie}')
x, y, k = best(3, [1, 3], [.5, .5], .25, .25); print('alpha = beta = 1/4, candidates of 1 and 3 tokens: best candidate', round(y, 4), 'best mask', round(x, 4))
low = sum(best(N, [1, N], [be / (al + be), al / (al + be)], al, be)[0] > max(best(N, [1, N], [be / (al + be), al / (al + be)], al, be)[1] + 1e-12, 0) for N in (3, 4) for al in (.1, .2, .3) for be in (.1, .2, .3)); print('alpha + beta < 1: another mask is better in', low, 'of 18 beliefs')
worst = 0.
for c in (.1, .3, .5, .7, .9):
    for d in (.1, .03):
        e = min(d / 4, c / 4, (1 - c) / 4); L = int(np.ceil(4 / d)); t = np.array([1, L, L * L]); p = np.array([1 - c - e, 2 * e, c - e]); pi = np.array([p[j:].sum() for j in range(3)]); k = int((pi > c).sum()) - 1; q = np.array([sum(p[j] * min(a, t[j]) / max(a, t[j]) for j in range(3)) for a in t]); assert q[k] <= d and q.max() >= max(c, 1 - c) - d, (c, d, q, k); worst = max(worst, q[k])
print('cut at a level: in all 10 cases at most delta, a candidate has at least max(c, 1 - c) - delta')
for d in (.5, .2, .1):
    e = d / 2; t2 = int(np.ceil(8 / e ** 2)); t1 = int(e * e * t2 / 2); N = 4 * t2; h = np.concatenate([np.ones(t1), np.full(t2 - t1, e), np.zeros(N - t2)]); v = {}
    for cut in (0., e): hi = h > cut; w = hi.mean(); v[cut] = w * (1 - w) * (h[hi].mean() - h[~hi].mean()) ** 2
    q = lambda a: (1 - e) * min(a, t1) / max(a, t1) + e * min(a, t2) / max(a, t2); a = t2 if v[0.] > v[e] else t1; assert a == t2 and q(t2) <= d and q(t1) >= 1 - d / 2; print(f'Otsu, delta {d}: returns {a} pixels, expected IoU {q(a):.3f}; the other candidate {q(t1):.3f}')
