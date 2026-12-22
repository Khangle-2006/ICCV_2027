"""Would averaging several value networks help?  ens.py S DEVFILE NAME+NAME+... ...   (CPU)"""
import sys, os, math; S, dv = sys.argv[1:3]; os.environ['CUDA_VISIBLE_DEVICES'] = ''; sys.path[:0] = [S + '/r5/code', '<ROUND4>/research']; import torch, numpy as np, gh, torch.nn as nn, torch.nn.functional as F; torch.set_num_threads(8)
def part(f, a, b, ns): t = open(f'{S}/r5/code/{f}.py').read(); exec(t[t.index(a):t.index(b)], ns); return ns
A9 = part('stage9', 'def lam(ks)', 'def balance', dict(nn=nn, torch=torch, math=math, gh=gh, F=F, dev='cpu')); OUT = '<LIGH_BIG>/out'; E = torch.load(f'{OUT}/{dv}.pt', map_location='cpu', weights_only=False); C = {}
def values(nm):
    if nm in C: return C[nm]
    c = torch.load(f'{OUT}/{nm}.pt', map_location='cpu', weights_only=False); A = c['args']; o = {}
    for st, d in E.items():
        n = len(d['q']); net = A9['Across'](int(A['d']), int(A['layers']), drop=A['drop'], din=d['z'].shape[-1], own=int(A['own']), twoheads=int(A['two']), bel=int(A.get('bel', 0)), imag=int(A.get('imag', 0))); net.load_state_dict(c['sd']); net.eval()
        with torch.no_grad(): o[st] = torch.cat([net({k: d[k][i:i + 64].float() for k in ('z', 'q', 'w')}, torch.ones(min(64, n - i), len(d['zoom']), dtype=torch.bool), d['ks'], d['zoom']) for i in range(0, n, 64)])
    C[nm] = o; return o
for spec in sys.argv[3:]:
    r = []
    for st, d in E.items(): v = sum(torch.sigmoid(values(nm)[st]) for nm in spec.split('+')); n = len(v); I = d['iou'][:, :, 0].float().reshape(n, -1); j = v.reshape(n, -1).argmax(1); r.append(100 * I[torch.arange(n), j].mean().item()); 
    print(f'{spec:60s} mean {np.mean(r):.2f} |', ' '.join(f'{x:.1f}' for x in r), flush=True)
