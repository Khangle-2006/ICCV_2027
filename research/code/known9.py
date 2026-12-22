"""Only points whose label is known may be asked about: see askknown.py"""
import os, numpy as np, torch, torch.nn.functional as F, engine9 as e9; ON = os.environ.get('KNOWN', '1') == '1'; CUR, SEEN = [], {}


def wrap(m):
    old = m.pooled_question

    def new(st, rd, p, ks, l, i, rings, rule='value'):
        a, w, M = st['L'][l], st['L'][l]['w'][i], CUR[0][i]; Q = torch.as_tensor(rings, device=e9.dev); s = (rd[l]['shell'][i][None] == Q[:, None]).float().reshape(1, len(rings), a['th'], a['tw']); j = (F.avg_pool2d(F.pad(s, (1, 1, 1, 1)), 3, 1) * s)[0].flatten(1).argmax(1).cpu().numpy(); ok = []
        for t in j: x, y = ((t % a['tw'] + .5) * m.ps + float(w[1])) / float(w[3]), ((t // a['tw'] + .5) * m.ps + float(w[0])) / float(w[2]); ok.append(M[min(int(y * M.shape[0]), M.shape[0] - 1), min(int(x * M.shape[1]), M.shape[1] - 1)] >= 0)
        ok = np.array(ok); r = old(st, rd, p, ks, l, i, rings[ok] if ON else rings, rule) if ok.any() or not ON else (None, 0., 0., 0.); c = SEEN.setdefault(rule if isinstance(rule, str) else 'random', [0, 0])
        if r[0] is not None: c[0] += 1; c[1] += int(not ok[list(rings).index(r[0])])
        return r
    m.pooled_question = new
