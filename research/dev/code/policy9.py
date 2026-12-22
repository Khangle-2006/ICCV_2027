"""How many looks, and which? Uses the dev readings kept by stage9.py (KEEP=1) and a trained cross-look network.
Policies at equal numbers of looks: imagined value (ours), fixed orders, random, a size rule, always the closest, and the best look in hindsight.
usage: policy9.py S DEVFILE STAGE2 [set,set]"""
import sys, os, json; S, df, s2 = sys.argv[1:4]; sys.path.insert(0, S + '/r5/code'); _a = sys.argv; sys.argv = [_a[0], S, 'x', '0', 'x']; import numpy as np, torch, stage9; sys.argv = _a; torch.cuda.set_per_process_memory_fraction(.25); dev = 'cuda'; rng = np.random.default_rng(0)
from engine9 import load_across
OUT = stage9.OUT; net = load_across(S, s2 if os.path.isfile(s2) else f'{OUT}/{s2}.pt'); D = torch.load(df if os.path.isfile(df) else f'{OUT}/{df}.pt', map_location='cpu', weights_only=False); sets = _a[4].split(',') if len(_a) > 4 else list(D)


@torch.no_grad()
def table(d):
    """values of all 2^4 - 1 sets of looks: q[mask] n x 4 x K"""
    n = len(d['q']); out = {}
    for m in range(1, 16):
        seen = torch.tensor([(m >> l) & 1 for l in range(4)], dtype=torch.bool, device=dev); out[m] = torch.cat([torch.sigmoid(net({k: d[k][a:a + 256].to(dev).float() for k in ('z', 'q', 'w')}, seen.expand(min(256, n - a), 4), d['ks'].to(dev), d['zoom'].to(dev).float())) for a in range(0, n, 256)]).cpu().numpy()
    return out


def run(d, name):
    q = table(d); I = d['iou'].numpy()[:, :, 0]; n = len(I); g = np.arange(n); zo = d['zoom'].numpy(); ks = d['ks'].numpy(); bits = lambda m: [l for l in range(4) if (m >> l) & 1]
    Q = np.stack([np.zeros_like(q[1])] + [q[m] for m in range(1, 16)]); seen = np.array([[(m >> l) & 1 for l in range(4)] for m in range(16)], bool)
    def answer(m): v = np.where(seen[m][:, :, None], Q[m, g], -1).reshape(n, -1); b = v.argmax(1); return v.max(1), b // Q.shape[-1], b % Q.shape[-1]
    def score(m): _, l, k = answer(m); return I[g, l, k].mean()
    R = {}
    for nm in ('imagined value (ours)', 'order 1, 1.5, 2, 3', 'order 1, 3, 2, 1.5', 'order 1, 2, 3, 1.5', 'random order', 'size of the current answer', 'hindsight'):
        m = np.ones(n, int); c = [score(m)]
        for step in range(3):
            v, l, k = answer(m); un = ~seen[m]
            if nm.startswith('imag'): w = np.where(un, Q[m, g].max(-1), -1)
            elif nm.startswith('order'): o = [list((1., 1.5, 2., 3.)).index(float(x)) for x in nm[6:].split(', ')]; w = np.where(un, -np.array([o.index(j) for j in range(4)])[None] * 1., -9)
            elif nm.startswith('random'): w = np.where(un, rng.random((n, 4)), -1)
            elif nm.startswith('size'): a = ks[l, k] / zo[l] ** 2; w = np.where(un, -np.abs(np.log(a[:, None] * zo[None] ** 2 / 200.)), -99)                          # the look in which the answer would cover about 200 tokens
            else: w = np.where(un, np.stack([I[g, answer(m | (1 << j))[1], answer(m | (1 << j))[2]] for j in range(4)], 1), -1)
            m = m | (1 << w.argmax(1)); c.append(score(m))
        R[nm] = [round(100 * x, 1) for x in c]
    R['one look only: zoom 1, 1.5, 2, 3'] = [round(100 * score(np.full(n, 1 << j)), 1) for j in range(4)]; cur = []
    for tau in (-.12, -.06, -.03, .0, .01, .02, .04, .08, .15):
        m = np.ones(n, int); act = np.ones(n, bool)
        for _ in range(3): v, _, _ = answer(m); w = np.where(~seen[m], Q[m, g].max(-1), -1); act &= w.max(1) - v > tau; m = np.where(act, m | (1 << w.argmax(1)), m)
        cur.append((tau, round(float(seen[m].sum(1).mean()), 2), round(100 * score(m), 1)))
    R['stop when no look promises more than tau: (tau, looks, IoU)'] = cur; un = ~seen[np.ones(n, int)]; rr = [np.corrcoef(Q[1][:, j].max(-1), I[:, j].max(-1))[0, 1].round(3) for j in range(4)]; R['correlation of the imagined best value with the best IoU of looks 1..4, after look 1'] = rr
    print('==', name, n); [print(f'  {k:34s}', v) for k, v in R.items()]; return R


res = {st: run(D[st], st) for st in sets}; json.dump(res, open(f'{OUT}/policy_{os.path.basename(s2).replace(".pt", "")}.json', 'w'), default=str)
