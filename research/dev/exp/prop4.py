"""Claim: if the share of every shell that belongs to T does not increase along the chain, then IoU(S_k, T) = sum_l Lam_kl p_l with p >= 0 and sum p <= sqrt(g_1 * recall) <= 1. Exact inverse, double precision."""
import numpy as np; rng = np.random.default_rng(0)
def solve(s, r, t): q = r / (s + t - r); L = np.minimum(s[:, None], s) / np.maximum(s[:, None], s); return np.linalg.solve(L, q), q
lo, hi, gap, n = 0., 0., 0., 0
for trial in range(200000 // 10):
    K = int(rng.integers(1, 40)); d = rng.exponential(1, K) * np.exp(rng.normal(0, 1.5, K)) + 1e-3; s = np.cumsum(d); g = np.sort(rng.beta(*rng.choice([.2, .5, 1, 3], 2), K))[::-1]; r = np.cumsum(g * d); t = r[-1] + rng.choice([0, rng.exponential(1) * s[-1]]); p, q = solve(s, r, t); lo = min(lo, p.min()); b = np.sqrt(g[0] * r[-1] / t); hi = max(hi, p.sum() - b); gap = max(gap, p.sum()); n += 1
print('shares not increasing:', n, 'cases, smallest p', f'{lo:.1e}', '| largest (sum p - bound)', f'{hi:.1e}', '| largest sum p', round(gap, 4))
neg = []; ms = []
for trial in range(20000): K = int(rng.integers(2, 40)); d = rng.exponential(1, K) + 1e-3; s = np.cumsum(d); g = rng.random(K); r = np.cumsum(g * d); p, q = solve(s, r, r[-1]); neg.append(p.min() < -1e-9); ms.append(p.sum())
print('shares in random order: p has a negative entry in', round(float(np.mean(neg)), 3), 'of the cases; largest sum', round(float(np.max(ms)), 3))
c = 0
for trial in range(20000):                                                                        # integer sets: a chain of whole tokens whose shells are ordered by share
    K = int(rng.integers(2, 12)); d = rng.integers(1, 20, K); g = np.sort(rng.random(K))[::-1]; a = np.round(g * d).astype(int); o = np.argsort(-(a / d), kind='stable'); d, a = d[o], a[o]; s, r = np.cumsum(d).astype(float), np.cumsum(a).astype(float)
    if r[-1] == 0: continue
    p, q = solve(s, r, r[-1] + rng.integers(0, 10)); c += p.min() < -1e-9 or p.sum() > 1 + 1e-9
print('whole tokens: violations', c)
