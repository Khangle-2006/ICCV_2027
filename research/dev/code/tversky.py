"""Check of the sharper first theorem. Truth T is one of nested sets T_1 c ... c T_m with any probabilities. Score of a mask A against T:
Tversky(a,b) = |A&T| / (|A&T| + a |A\\T| + b |T\\A|)   (IoU a=b=1, Dice a=b=1/2, F_beta: a + b = 1).
Claim: the best of ALL masks is one of the T_i for every law iff a + b >= 1. Random attacks over fractional ring fillings (atoms can be arbitrarily fine)."""
import numpy as np; rng = np.random.default_rng(0)


def best_over_all(t, p, a, b, grid=4000):
    """sup over masks = sup over total size s of the inner-first filling (shown optimal below), on a fine grid"""
    s = np.concatenate([np.linspace(1e-6, t[-1], grid), t]); i = np.minimum(s[:, None], t); v = (p * i / (i + a * np.maximum(s[:, None] - t, 0) + b * np.maximum(t - s[:, None], 0))).sum(1); return v.max(), v[-len(t):].max()


def ring_search(t, p, a, b, n=4000):
    """random fillings of the rings (not inner-first), to attack the inner-first step itself"""
    r = np.diff(np.concatenate([[0], t])); f = rng.random((n, len(t))) ** rng.choice([.2, 1, 5], (n, 1)); f[: n // 2] = (f[: n // 2] > .5); x = f * r; tot = x.sum(1, keepdims=True); i = x.cumsum(1); return (p * i / np.maximum(i + a * (tot - i) + b * (t - i), 1e-12)).sum(1).max()


for a, b in ((1, 1), (.5, .5), (.2, .8), (.8, .2), (2, .1), (0.0, 1.), (1., 0.), (.45, .45), (.3, .5), (.1, .1)):
    worst = -1; w2 = -1
    for _ in range(3000):
        m = rng.integers(2, 6); t = np.sort(np.exp(rng.random(m) * rng.choice([.2, 1, 5]))); p = rng.dirichlet(np.ones(m) * rng.choice([.3, 1, 5])); s, c = best_over_all(t, p, a, b, 600); worst = max(worst, s - c)
        if _ < 600: w2 = max(w2, ring_search(t, p, a, b, 800) - c)
    print(f'a={a} b={b} a+b={a + b:.2f}: largest gain of any size over the best hypothesis {worst:.5f} ; of a random filling {w2:.5f}')
