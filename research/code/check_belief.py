"""prop:belief, second version, in exact arithmetic where possible.
(a) q = Lam p with p >= 0  <=>  s q is concave, non-decreasing in s^2 (value 0 at 0); p_k = s_k (m_k - m_{k+1}).  (b) regions whose ring shares do not increase have such curves, sum p <= sqrt(g_1 recall) <= 1, = 1 only for a stop.
(c) the least such curve above any values (a hull) keeps the maximum and the best stop, and no smaller belief curve lies above the values (checked against a linear programme)."""
import sys, numpy as np; from fractions import Fraction as Fr
def slopes(s, q): m = []; s0 = q0 = Fr(0); [(m.append((a * b - s0 * q0) / (a * a - s0 * s0)), (s0 := a), (q0 := b)) for a, b in zip(s, q)]; return m + [Fr(0)]
def read(s, q): m = slopes(s, q); return [a * (m[k] - m[k + 1]) for k, a in enumerate(s)]
lam = lambda s: [[min(a, b) / max(a, b) for b in s] for a in s]
rng = np.random.default_rng(0); seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0; rng = np.random.default_rng(seed); n1 = n2 = n3 = viol = 0; tot1 = 0; stops = 0
for _ in range(1500):
    K = int(rng.integers(1, 9)); s = [Fr(int(x)) for x in np.sort(rng.choice(np.arange(1, 200), K, replace=False))]; L = lam(s)
    q = [Fr(int(rng.integers(0, 50)), 50) for _ in s]; p = read(s, q); assert all(sum(L[k][l] * p[l] for l in range(K)) == q[k] for k in range(K)); n1 += 1                       # closed inverse
    m = slopes(s, q); assert (min(p) >= 0) == all(m[k] >= m[k + 1] for k in range(K))                                                                                           # criterion (by construction) ...
    p0 = [Fr(int(x), 100) for x in rng.integers(0, 30, K)]; q0 = [sum(L[k][l] * p0[l] for l in range(K)) for k in range(K)]; m0 = slopes(s, q0); assert all(m0[k] >= m0[k + 1] for k in range(K)) and read(s, q0) == p0; n2 += 1   # ... and every belief curve meets it
    # regions: ring k holds (s_k - s_{k-1}) tokens, share g_k = h_k / ring; outside of S_K the region has o more tokens
    ring = [s[0]] + [s[k] - s[k - 1] for k in range(1, K)]; g = sorted([Fr(int(x), 20) for x in rng.choice([0, 1, 3, 7, 10, 15, 19, 20, 20, 20], K)], reverse=True); o = Fr(int(rng.choice([0, 0, 0, 5, 60]))); r = np.cumsum([a * b for a, b in zip(g, ring)]).tolist(); t = r[-1] + o
    if t == 0: continue
    q = [r[k] / (s[k] + t - r[k]) for k in range(K)]; p = read(s, q); S = sum(p); assert min(p) >= 0, (s, g, o); assert S * S <= g[0] * r[-1] / t; is_stop = max(q) == 1; assert (S == 1) == is_stop, (s, g, o, S); assert 1 - S <= 1 - max(q); stops += is_stop; n3 += 1
print(f'exact: inverse {n1}, belief curves {n2}, regions {n3} (of these {stops} are stops): no violation', flush=True)
# (c) hull against a linear programme
from scipy.optimize import linprog
def hull(s, q):
    x = np.r_[0, s ** 2]; f = np.r_[0, s * q]; j = int(f.argmax()); f = f.copy(); f[j:] = f[j]; h = [0]
    for k in range(1, len(x)):
        while len(h) > 1 and (f[h[-1]] - f[h[-2]]) * (x[k] - x[h[-1]]) <= (f[k] - f[h[-1]]) * (x[h[-1]] - x[h[-2]]): h.pop()
        h.append(k)
    F = np.interp(x, x[h], f[h]); m = np.r_[np.diff(F) / np.diff(x), 0]; return s * (m[:-1] - m[1:]), F[1:] / s
worst = [0, 0, 0, 0]
for _ in range(1500):
    K = int(rng.integers(1, 30)); s = np.sort(rng.choice(np.arange(1, 1025), K, replace=False)).astype(float); q = rng.random(K) if rng.random() < .5 else np.clip(np.exp(-np.abs(np.log(s / rng.choice(s)))) * rng.random() + .1 * rng.random(K), 0, 1); p, v = hull(s, q); L = np.minimum.outer(s, s) / np.maximum.outer(s, s); worst[0] = max(worst[0], -p.min()); worst[1] = max(worst[1], (q - L @ p).max(), np.abs(L @ p - v).max()); worst[2] = max(worst[2], abs(v.max() - q.max())); assert v.argmax() == q.argmax()
    k = int(rng.integers(K)); r = linprog(L[k], A_ub=-L, b_ub=-q, bounds=[(0, None)] * K, method='highs'); worst[3] = max(worst[3], v[k] - r.fun)                                                  # no belief curve above the values is smaller at stop k
print('hull: smallest p, amount below the values, change of the maximum, excess over the smallest belief curve above the values:', [f'{w:.1e}' for w in worst])
