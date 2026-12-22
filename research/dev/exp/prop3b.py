"""More cases for the question proposition: 1 and 2 questions against the best 2 and 4 of ALL masks, for nested and for arbitrary candidates."""
import itertools, numpy as np, sys; rng = np.random.default_rng(int(sys.argv[1])); NT = int(sys.argv[2])
def sc(M, T, a, b): i = len(M & T); d = i + a * len(M - T) + b * len(T - M); return i / d if d > 0 else 1.
def A(X, p, has, live, n, N):
    one = (X[:, live] @ p[live]).max() if len(live) else 0.
    if n == 0 or len(live) < 2: return one
    return max([one] + [A(X, p, has, live[has[j, live]], n - 1, N) + A(X, p, has, live[~has[j, live]], n - 1, N) for j in range(N)])
def Bst(X, p, r): c = np.array(list(itertools.combinations(range(len(X)), min(r, len(X))))); return max((X[c[a:a + 4000]].max(1) @ p).max() for a in range(0, len(c), 4000))
res = {True: [], False: []}
for t in range(NT):
    nested = t % 2 == 0; N = int(rng.integers(3, 5)); masks = [frozenset(c) for r in range(1, N + 1) for c in itertools.combinations(range(N), r)]; a, b = (1, 1) if t % 4 < 2 else tuple(rng.uniform(.5, 1.6, 2))
    if nested: pi = rng.permutation(N); sz = np.sort(rng.choice(np.arange(1, N + 1), size=int(rng.integers(2, N + 1)), replace=False)); Ts = [frozenset(pi[:s].tolist()) for s in sz]
    else: Ts = [masks[i] for i in rng.choice(len(masks), size=min(5, len(masks)), replace=False)]
    p = rng.dirichlet(np.full(len(Ts), .7)); X = np.array([[sc(M, T, a, b) for T in Ts] for M in masks]); has = np.array([[j in T for T in Ts] for j in range(N)])
    for n in (1, 2): res[nested].append((n, Bst(X, p, 2 ** n) - A(X, p, has, np.arange(len(Ts)), n, N)))
for k, v in res.items():
    v = np.array(v)
    for n in (1, 2): g = v[v[:, 0] == n, 1]; print('nested' if k else 'arbitrary', 'questions', n, 'cases', len(g), 'largest', f'{g.max():.2e}', 'smallest', f'{g.min():.1e}', 'share strictly less', round(float((g > 1e-9).mean()), 3), 'mean loss', round(float(g.mean()), 4))
