"""Questions and answers, cases in which the check can fail: five or six nested candidates on five or six tokens (four answers are then not perfect), any alpha, beta >= 0, all masks, all sets of 1, 2, 4 answers, all strategies with
0, 1, 2 questions about a token, and all strategies with questions of any kind (any split of the candidates).   usage: check_question_all_masks.py seed nested arbitrary"""
import itertools, numpy as np, sys; seed, N1, N2 = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); rng = np.random.default_rng(seed)
def sc(M, T, a, b): i = len(M & T); d = i + a * len(M - T) + b * len(T - M); return i / d if d > 0 else 1.
def tree(X, p, splits, live, n, memo):
    key = (live, n)
    if key in memo: return memo[key]
    ix = [k for k in range(len(p)) if live >> k & 1]; one = float((X[:, ix] @ p[ix]).max()) if ix else 0.; best = one
    if n and len(ix) > 1:
        for s in splits:
            y = live & s; z = live & ~s
            if y and z: best = max(best, tree(X, p, splits, y, n - 1, memo) + tree(X, p, splits, z, n - 1, memo))
    memo[key] = best; return best
def B(X, p, r):
    X = np.unique(X.round(12), axis=0); r = min(r, len(X)); c = np.array(list(itertools.combinations(range(len(X)), r))); return max(float((X[c[a:a + 20000]].max(1) @ p).max()) for a in range(0, len(c), 20000))
d1 = []; d2 = []; b4 = []
for t in range(N1):
    N = int(rng.integers(5, 7)); K = int(rng.integers(5, N + 1)); pi = rng.permutation(N); sz = np.sort(rng.choice(np.arange(1, N + 1), K, replace=False)); Ts = [frozenset(pi[:s].tolist()) for s in sz]; a, b = [(1., 1.), tuple(rng.uniform(.5, 1.6, 2)), tuple(rng.uniform(0, .5, 2)), (0., 1.), (1., 0.)][t % 5]; p = rng.dirichlet(np.full(K, .9)); masks = [frozenset(c) for r in range(1, N + 1) for c in itertools.combinations(range(N), r)]; X = np.array([[sc(M, T, a, b) for T in Ts] for M in masks])
    tok = list({sum(1 << k for k, T in enumerate(Ts) if j in T) for j in range(N)}); anyq = list(range(1, 2 ** (K - 1)))
    for n in (0, 1, 2): A, Aa, Bb = tree(X, p, tok, 2 ** K - 1, n, {}), tree(X, p, anyq, 2 ** K - 1, n, {}), B(X, p, 2 ** n); d1.append((n, abs(A - Bb), abs(Aa - Bb), Aa - A)); n == 2 and b4.append(Bb)
d1 = np.array(d1); print('nested', N1, 'beliefs: largest |token questions - answers|', [f'{d1[d1[:, 0] == n, 1].max():.1e}' for n in (0, 1, 2)], '| any question - token question', f'{d1[:, 3].max():.1e}', '| four answers reach', round(min(b4), 3), 'to', round(max(b4), 4), 'below one in', int((np.array(b4) < 1 - 1e-9).sum()), flush=True)
for t in range(N2):
    N = 4 + t % 2; masks = [frozenset(c) for r in range(1, N + 1) for c in itertools.combinations(range(N), r)]; Ts = [masks[i] for i in rng.choice(len(masks), 5, replace=False)]; p = rng.dirichlet(np.full(5, 1.)); X = np.array([[sc(M, T, 1, 1) for T in Ts] for M in masks]); tok = list({sum(1 << k for k, T in enumerate(Ts) if j in T) for j in range(N)}); anyq = list(range(1, 16))
    for n in (1, 2) if t % 6 < 2 else (1,): Bb = B(X, p, 2 ** n); d2.append((N, n, Bb - tree(X, p, tok, 31, n, {}), abs(Bb - tree(X, p, anyq, 31, n, {}))))
d2 = np.array(d2); [print(f'arbitrary regions, {N} tokens, {n} question(s): {len(g)} beliefs, token questions worth less in {100 * (g[:, 2] > 1e-9).mean():.0f} %, never more: {g[:, 2].min() > -1e-9}, any question = answers: {g[:, 3].max():.1e}', flush=True) for N in (4, 5) for n in (1, 2) for g in [d2[(d2[:, 0] == N) & (d2[:, 1] == n)]] if len(g)]
