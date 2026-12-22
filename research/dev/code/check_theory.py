"""Numerical attacks on the planned theorems (exhaustive on small sets, random graphs for the growth bound)."""
import numpy as np, itertools
rng = np.random.default_rng(0)

# T1: nested hypotheses -> the best mask over ALL subsets is one of the hypotheses
bad = 0; gap = 0
for trial in range(400):
    n = 9; a = rng.exponential(1, n) if trial % 2 else np.ones(n); cuts = np.sort(rng.choice(np.arange(1, n + 1), rng.integers(1, 5), replace=False)); perm = rng.permutation(n); H = [set(perm[:c]) for c in cuts]; p = rng.dirichlet(np.ones(len(H)) * rng.choice([.2, 1, 5]))
    def v(A): return sum(pi * a[list(A & h)].sum() / a[list(A | h)].sum() for pi, h in zip(p, H))
    best = max(v(set(c)) for r in range(1, n + 1) for c in itertools.combinations(range(n), r)); bh = max(v(h) for h in H); bad += best > bh + 1e-12; gap = max(gap, best - bh)
print('T1 violations', bad, 'largest gap', gap)

# T2: any law of T, any chain: loss of the best chain element <= 2 E[min distance to the chain]
bad = 0; ratio = []
for trial in range(400):
    n = 8; perm = rng.permutation(n); cuts = np.sort(rng.choice(np.arange(1, n + 1), rng.integers(1, 6), replace=False)); C = [set(perm[:c]) for c in cuts]; m = rng.integers(1, 6)
    if trial % 2: T = [set(np.flatnonzero(rng.random(n) < rng.random())) | {int(perm[0])} for _ in range(m)]
    else: T = [set(C[rng.integers(len(C))]) ^ ({int(rng.integers(n))} if rng.random() < .5 else set()) or {int(perm[0])} for _ in range(m)]
    p = rng.dirichlet(np.ones(m)); J = lambda A, B: len(A & B) / len(A | B); v = lambda A: sum(q * J(A, t) for q, t in zip(p, T)); best = max(v(set(c)) for r in range(1, n + 1) for c in itertools.combinations(range(n), r)); bc = max(v(r) for r in C); eps = sum(q * min(1 - J(r, t) for r in C) for q, t in zip(p, T)); bad += best - bc > 2 * eps + 1e-12
    if eps > 1e-9: ratio.append((best - bc) / eps)
print('T2 violations', bad, 'largest loss / eps', max(ratio), 'mean', np.mean(ratio))

# T3: value curve <-> belief: q = K pi with K = exp(-|x_k - x_l|); the inverse is tridiagonal
x = np.sort(rng.uniform(0, 7, 12)); K = np.exp(-np.abs(x[:, None] - x[None])); P = np.linalg.inv(K); off = np.abs(P[np.abs(np.subtract.outer(np.arange(12), np.arange(12))) > 1]).max(); print('T3 largest entry of the inverse outside three diagonals', off)

# T4: growth covers a weakly attached thing: R_i >= 1 - r (rho|O| + c) inside, #{outside: R >= th} <= c / (rho th)
worst_in, worst_out, viol = 9, 9, 0
for trial in range(3000):
    n, o = rng.integers(8, 40), None; o = rng.integers(2, n - 1); W = rng.random((n, n)) * (rng.random((n, n)) < rng.uniform(.2, 1)) * 10 ** rng.uniform(-2, 1); W = np.triu(W, 1); W = W + W.T; inn = np.arange(n) < o; X = np.outer(inn, ~inn); W = np.where(X | X.T, W * 10 ** rng.uniform(-5, 0), W); rho = 10 ** rng.uniform(-5, 0); LO = np.diag(W[:o, :o].sum(1)) - W[:o, :o]
    if np.linalg.matrix_rank(LO) < o - 1: continue
    G = np.linalg.inv(np.diag(W.sum(1) + rho) - W); p = rng.integers(o); R = G[:, p] / G[p, p]; Li = np.linalg.pinv(LO); r = max(Li[i, i] + Li[p, p] - 2 * Li[i, p] for i in range(o)); c = W[:o, o:].sum()
    lhs = R[:o].min(); rhs = 1 - r * (rho * o + c); viol += lhs < rhs - 1e-9; worst_in = min(worst_in, lhs - rhs); th = 10 ** rng.uniform(-3, 0); k = (R[o:] >= th).sum(); viol += k > c / (rho * th) + 1e-9; worst_out = min(worst_out, c / (rho * th) - k)
    if rhs > 0: S = R >= rhs; J = (S[:o].sum()) / (o + S[o:].sum()); viol += J < 1 / (1 + c / (rho * o * rhs)) - 1e-9
print('T4 violations', viol, 'smallest slack inside', worst_in, 'outside', worst_out)
