"""What differs between second stages on the same readings: chosen size, chosen look, predicted value, true IoU, and how much is lost by the choice among looks and
by the choice inside a look.   usage: cmp9.py S DEVFILE STAGE2 STAGE2 ...   (CPU)"""
import sys; S, dv = sys.argv[1:3]; sys.path.insert(0, S + '/r5/code'); sys.path.insert(0, '<ROUND4>/research'); import os; os.environ['CUDA_VISIBLE_DEVICES'] = ''; import torch, numpy as np; torch.set_num_threads(8)
import importlib, types; src = open(S + '/r5/code/stage9.py').read(); import re
import gh, math, torch.nn as nn, torch.nn.functional as F
ns = {'nn': nn, 'torch': torch, 'math': math, 'gh': gh, 'F': F, 'dev': 'cpu'}; a, b = src.index('class Across'), src.index('def balance'); exec(src[a:b], ns); OUT = '<LIGH_BIG>/out'; E = torch.load(f'{OUT}/{dv}.pt', map_location='cpu', weights_only=False); Q = {}
for st, d in E.items():
    if os.environ.get('ONLY', st) != st: continue
    n = len(d['q']); I = d['iou'][:, :, 0].float(); z = d['zoom']; ks = d['ks']; grp = d['iou'].shape[2] > 1; G = d['iou'][:, :, -1].float() if grp else I; size = ks.float() / z[:, None] ** 2 / 1024; print(f'--- {st} {n} pokes; best region {float(I.amax((1, 2)).mean()):.4f}')
    for nm in sys.argv[3:]:
        c = torch.load(f'{OUT}/{nm}.pt', map_location='cpu', weights_only=False); A = c['args']; net = ns['Across'](int(A['d']), int(A['layers']), drop=A['drop'], din=d['z'].shape[-1], own=int(A['own']), twoheads=int(A['two']), bel=int(A.get('bel', 0)), imag=int(A.get('imag', 0))); net.load_state_dict(c['sd']); net.eval()
        with torch.no_grad(): q = torch.cat([net({k: d[k][i:i + 64].float() for k in ('z', 'q', 'w')}, torch.ones(min(64, n - i), len(z), dtype=torch.bool), ks, z) for i in range(0, n, 64)])
        Q[st, nm] = q; p = torch.sigmoid(q); f = p.reshape(n, -1); j = f.argmax(1); l, k = j // q.shape[2], j % q.shape[2]; g = torch.arange(n); t = I[g, l, k]; il = I[g, l].amax(1); per = [float(I[:, v].gather(1, p[:, v].argmax(1)[:, None]).mean()) for v in range(len(z))]; sz = size[l, k]; tb = I.reshape(n, -1).argmax(1); st_ = size[tb // q.shape[2], tb % q.shape[2]]
        print(f'{nm:14s} chosen {float(t.mean()):.4f} group {float(G[g, l, k].mean()):.4f} | predicted {float(f[g, j].mean()):.3f} | best stop inside the chosen look {float(il.mean()):.4f} | each look alone {[round(v, 3) for v in per]} | looks used {[round(float((l == v).float().mean()), 2) for v in range(len(z))]} | size chosen/best (median ratio) {float((sz / st_).log().median().exp()):.2f}, too small by half {float((sz < st_ / 2).float().mean()):.2f}, too large by two {float((sz > st_ * 2).float().mean()):.2f}')
