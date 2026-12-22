import itertools, numpy as np
from fractions import Fraction as Fr
iou = lambda a, b: Fr(len(a & b), len(a | b))
R = [frozenset(x) for x in ('ab', 'bc', 'ac', 'de', 'ef', 'df')]; M = [frozenset(c) for r in range(1, 7) for c in itertools.combinations('abcdef', r)]; X = {m: [iou(m, t) for t in R] for m in M}
best = lambda live: max(sum(X[m][k] for k in live) for m in M) / 6
print('one answer', best(range(6)), '| two answers', max(sum(max(a, b) for a, b in zip(X[m], X[n])) for m, n in itertools.combinations(M, 2)) / 6, '| one token question', max(best([k for k in range(6) if j in R[k]]) + best([k for k in range(6) if j not in R[k]]) for j in 'abcdef'), '| inside abc?', best([0, 1, 2]) + best([3, 4, 5]), '| any question', max(best([k for k in range(6) if s >> k & 1]) + best([k for k in range(6) if not s >> k & 1]) for s in range(1, 32)))
s = np.array([1, 6, 20, 40.]); p = np.array([.2, .2, .3, .3]); L = np.minimum.outer(s, s) / np.maximum.outer(s, s); V = lambda i, j: (L[:, i:j] @ p[i:j]).max(); one = {r: V(0, r) + V(r, 4) for r in (1, 2, 3)}; print('first question', {k + 1: round(v, 4) for k, v in one.items()}); r = max(one, key=one.get); sub = lambda i, j: max([V(i, j)] + [V(i, k) + V(k, j) for k in range(i + 1, j)]); print('greedy then best second', round(sub(0, r) + sub(r, 4), 4), '| best plan', max(round(sub(0, k) + sub(k, 4), 4) for k in (1, 2, 3)))
