"""Brute force: for nested candidates, the best n adaptive membership questions are worth exactly as much as the best 2^n answers (the best picked by an oracle), also for other overlap measures;
for candidates that are not nested they are worth at most as much."""
import itertools, numpy as np; rng = np.random.default_rng(0)
def score(M, T, a, b): i = len(M & T); return i / (i + a * len(M - T) + b * len(T - M)) if i + a * len(M - T) + b * len(T - M) > 0 else 1.
def answers(Ts, p, masks, r, a, b):
    X = np.array([[score(M, T, a, b) for T in Ts] for M in masks]); best = 0
    if r == 1: return (X @ p).max()
    if r == 2: return max((np.maximum(X[i], X) @ p).max() for i in range(len(X)))
    return max((np.maximum(np.maximum(X[i], X[j])[None], Y2) @ p).max() for (i, j) in itertools.combinations(range(len(X)), 2) for Y2 in [np.maximum(X[:, None], X[None]).reshape(-1, X.shape[1])]) if r == 4 and len(X) < 16 else None
def questions(Ts, p, masks, n, a, b, N):
    live = [k for k in range(len(Ts)) if p[k] > 0]
    def V(live, n):
        one = max(sum(p[k] * score(M, Ts[k], a, b) for k in live) for M in masks) if live else 0.
        if n == 0 or len(live) < 2: return one
        return max([one] + [V([k for k in live if j in Ts[k]], n - 1) + V([k for k in live if j not in Ts[k]], n - 1) for j in range(N)])
    return V(live, n)
bad = 0; gap = []; tot = 0
for trial in range(300):
    N = int(rng.integers(3, 6)); masks = [frozenset(c) for r in range(1, N + 1) for c in itertools.combinations(range(N), r)]; a, b = (1, 1) if trial % 3 == 0 else tuple(rng.uniform(.5, 1.6, 2)); nested = trial % 4 != 3
    if nested: sz = sorted(rng.choice(np.arange(1, N + 1), size=int(rng.integers(2, N + 1)), replace=False)); pi = rng.permutation(N); Ts = [frozenset(pi[:s].tolist()) for s in sz]
    else: Ts = [masks[i] for i in rng.choice(len(masks), size=min(5, len(masks)), replace=False)]
    p = rng.dirichlet(np.full(len(Ts), .7))
    for n in (0, 1):
        q, s = questions(Ts, p, masks, n, a, b, N), answers(Ts, p, masks, 2 ** n, a, b); tot += 1
        if nested: bad += abs(q - s) > 1e-9
        else: assert q <= s + 1e-9; n and gap.append(s - q)
print('nested: cases where the two values differ', bad, '| not nested: questions are worth less in', round(float(np.mean(np.array(gap) > 1e-9)), 2), 'of the cases, by', round(float(np.mean(gap)), 3), 'on average;', tot, 'cases')
# larger nested cases by dynamic programming against brute force over chain members
def dp(s, p, r, a, b):
    K = len(s); X = np.array([[s[i] / (s[i] + b * (s[k] - s[i])) if i <= k else s[k] / (s[k] + a * (s[i] - s[k])) for k in range(K)] for i in range(K)]); V = np.zeros((K, K))
    for i in range(K):
        for j in range(i, K): V[i, j] = (X[i:j + 1, i:j + 1] @ p[i:j + 1]).max()
    W = V[0].copy()
    for _ in range(r - 1): W = np.array([max([W[j]] + [W[i - 1] + V[i, j] for i in range(1, j + 1)]) for j in range(K)])
    return W[-1], V, X
def tree(V, i, j, n): return V[i, j] if n == 0 or i == j else max([V[i, j]] + [tree(V, i, s, n - 1) + tree(V, s + 1, j, n - 1) for s in range(i, j)])
e = []
for trial in range(200):
    K = int(rng.integers(4, 10)); s = np.sort(rng.choice(np.arange(1, 60), K, replace=False)).astype(float); p = rng.dirichlet(np.full(K, .6)); a, b = (1, 1) if trial % 2 else tuple(rng.uniform(.5, 1.6, 2))
    for n in (1, 2, 3):
        w, V, X = dp(s, p, min(2 ** n, K), a, b); bf = max((np.max(X[list(c)], 0) @ p) for c in itertools.combinations(range(K), min(2 ** n, K))); e.append((abs(w - bf), abs(tree(V, 0, K - 1, n) - bf)))
print('dynamic programme against all sets of answers: largest difference', np.max(e, 0))
