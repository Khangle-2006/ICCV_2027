"""Checks code/decisions.py by brute force on small pictures: the belief is found again from its own scores, the answer beats every mask that can be drawn, the question beats a question about
any other pixel, offered answers are as good as the best set up to the greedy bound, and the belief agrees with the one of ligh.py.     usage: check_decisions.py CODE_FOLDER [N]"""
import sys, itertools; sys.path.insert(0, sys.argv[1]); import numpy as np, decisions
N = int(sys.argv[2]) if len(sys.argv) > 2 else 300; rng = np.random.default_rng(0); worst = dict(belief=0., answer=0., question=0., greedy=1., ligh=0.); asked = 0
for t in range(N):
    h, w = 3, 4; order = rng.permutation(h * w); m = int(rng.integers(2, 6)); s = np.sort(rng.choice(np.arange(1, h * w + 1), m, replace=False)); masks = []
    for k in s: a = np.zeros(h * w, bool); a[order[:k]] = True; masks.append(a.reshape(h, w))
    p = rng.dirichlet(np.full(m, .5)); lam = np.minimum.outer(s, s) / np.maximum.outer(s, s); q = lam @ p; i = rng.permutation(m); b = decisions.Belief([masks[j] for j in i], q[i])      # in any order
    worst['belief'] = max(worst['belief'], np.abs(b.p - p).max()); assert decisions.nestedness([masks[j] for j in i]) == 1 and np.allclose(b.expected(), q)
    if t < 60:                                                                                          # every one of the 2^12 masks
        M = ((np.arange(1, 2 ** (h * w))[:, None] >> np.arange(h * w)) & 1).astype(bool); T = np.stack([a.ravel() for a in masks]); I = M.astype(int) @ T.T; U = M.sum(1)[:, None] + T.sum(1)[None] - I; worst['answer'] = max(worst['answer'], float(((I / U) @ p).max() - q[i[b.best()]]))
    c = b.alternatives(2); have = lambda S: np.maximum.reduce([lam[i[j]] for j in S]) @ p; worst['greedy'] = min(worst['greedy'], have(c) / max(have(S) for S in itertools.combinations(range(m), 2)))
    e = b.doubt; gain = []
    for y in range(h):
        for x in range(w): inside = np.array([a[y, x] for a in masks]); Y, Z = lam @ (p * inside), lam @ (p * ~inside); gain.append(((1 - e) * Y + e * Z).max() + ((1 - e) * Z + e * Y).max() - q.max())
    z = b.question()
    if z is None: assert max(gain) < 1.001e-3, max(gain)
    else: asked += 1; worst['question'] = max(worst['question'], max(gain) - z.gain); u = np.array([a[z.xy[1], z.xy[0]] for a in masks]); b.reply(z.xy, True); v = p * np.where(u, 1 - e, e); assert np.allclose(b.p, v) and lam[i[b.best()]] @ v >= (lam @ v).max() - 1e-12
try:
    import torch, ligh
    for t in range(N): s = np.sort(rng.choice(np.arange(1, 900), 56, replace=False)); q = rng.random(56); worst['ligh'] = max(worst['ligh'], np.abs(decisions.belief(q, s) - ligh.belief(torch.tensor(q)[None], torch.tensor(s)[None])[0].numpy()).max())
except ImportError as e: print('ligh.py not compared:', e)
print('pictures', N, 'questions', asked, {k: float(f'{v:.2g}') for k, v in worst.items()}); assert worst['belief'] < 1e-9 and worst['answer'] < 1e-9 and worst['question'] <= 1.001e-3 and worst['greedy'] > 1 - 1 / np.e and worst['ligh'] < 1e-9; print('all good')
