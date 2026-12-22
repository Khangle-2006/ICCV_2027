"""Which look next? The belief over the size of the thing times how well a look reads things of that size (measured on the training pokes), against the hand rule and the imagined values.
usage: lookrule.py S DEVFILE STAGE2 READINGS   (CPU)"""
import sys; S, dv, nm, rdg = sys.argv[1:5]; import os; os.environ['CUDA_VISIBLE_DEVICES'] = ''; sys.path.insert(0, '<ROUND4>/research'); import torch, numpy as np, gh, math, torch.nn as nn, torch.nn.functional as F; torch.set_num_threads(10)
src = open(S + '/r5/code/stage9.py').read(); ns = {'nn': nn, 'torch': torch, 'math': math, 'gh': gh, 'F': F, 'dev': 'cpu'}; a, b = src.index('def lam(ks)'), src.index('def balance'); exec(src[a:b], ns); OUT = '<LIGH_BIG>/out'; E = torch.load(f'{OUT}/{dv}.pt', map_location='cpu', weights_only=False); c = torch.load(f'{OUT}/{nm}.pt', map_location='cpu', weights_only=False); A = c['args']; D = torch.load(f'{OUT}/{rdg}.pt', map_location='cpu', weights_only=False)
net = ns['Across'](int(A['d']), int(A['layers']), drop=A['drop'], din=D['z'].shape[-1], own=int(A['own']), twoheads=int(A['two']), imag=int(A.get('imag', 0))); net.load_state_dict(c['sd']); net.eval()
tok, I = D['tok'].float(), D['iou'].float(); q = (D['q'].float() - 100 * (D['w'][..., -1] > 0)); got = I.gather(2, q.argmax(2, keepdim=True))[..., 0]; best = I.amax(2); edges = torch.exp(torch.linspace(0, math.log(1200), 15)); mid = (edges[1:] * edges[:-1]).sqrt(); zo = D['zoom'].float()
def curve(v):                                                                                      # per look: mean over the pokes whose true region has that many tokens in the look
    out = torch.zeros(len(zo), 14)
    for l in range(len(zo)):
        b_ = torch.bucketize(tok[:, l].clamp(1, 1199), edges) - 1
        for k in range(14): m = b_.clamp(0, 13) == k; out[l, k] = v[m, l].mean() if m.sum() > 30 else float('nan')
    return out
C1, C2 = curve(got), curve(best); print('tokens', mid.round().int().tolist()); [print(f'zoom {zo[l]:.1f} reader alone', (100 * C1[l]).round().int().tolist() if not torch.isnan(C1[l]).any() else [None if x != x else round(100 * float(x)) for x in C1[l]], '| best stop', [None if x != x else round(100 * float(x)) for x in C2[l]]) for l in range(len(zo))]
pool = lambda C: torch.stack([C[:, k][~torch.isnan(C[:, k])].mean() if (~torch.isnan(C[:, k])).any() else torch.tensor(0.) for k in range(14)])
def interp(C, n): x = n.clamp(1, 1199).log(); m = mid.log(); j = torch.bucketize(x, m).clamp(1, 13); w = ((x - m[j - 1]) / (m[j] - m[j - 1])).clamp(0, 1); return C[j - 1] * (1 - w) + C[j] * w
for st, d in E.items():
    n = len(d['q']); z, ks = d['zoom'], d['ks']; g = torch.arange(n); Iv = d['iou'][:, :, 0].float()
    def val(seen):
        with torch.no_grad(): return torch.sigmoid(torch.cat([net({k: d[k][i:i + 64].float() for k in ('z', 'q', 'w')}, seen[i:i + 64], ks, z) for i in range(0, n, 64)]))
    s1 = torch.zeros(n, 4, dtype=torch.bool); s1[:, 0] = True; Q1 = val(s1); p = ns['unmix'](Q1, ks).float()[:, 0]; area = ks[0].float() / z[0] ** 2; base = Iv[g, 0, Q1[:, 0].argmax(1)].mean().item(); res = {}
    def two(l): s = s1.clone(); s[g, l] = True; v = torch.where(s[..., None], val(s), torch.tensor(-1.)).reshape(n, -1); j = v.argmax(1); return round(100 * Iv.reshape(n, -1)[g, j].mean().item(), 1)
    for name, C in (('reader-alone curve', pool(C1)), ('best-stop curve', pool(C2)), ('per-look reader curve', C1), ('per-look best curve', C2)):
        sc = torch.stack([(p * interp(torch.nan_to_num(C if C.dim() == 1 else C[l], nan=0.), area * z[l] ** 2)).sum(1) for l in range(4)], 1); sc[:, 0] = -9; res[name] = two(sc.argmax(1))
    cur = area[Q1[:, 0].argmax(1)]; sc = -(cur[:, None] * z[None] ** 2 / 200).log().abs(); sc[:, 0] = -99; res['hand rule: 200 tokens'] = two(sc.argmax(1)); im = Q1.amax(2); im[:, 0] = -1; res['imagined value'] = two(im.argmax(1)); m_ = (p * area.log()).sum(1) / p.sum(1); sc = -(m_[:, None] + 2 * z.log()[None] - math.log(200)).abs(); sc[:, 0] = -99; res['mean log size, 200 tokens'] = two(sc.argmax(1))
    for l in (1, 2, 3): res[f'always zoom {float(z[l]):.1f}'] = two(torch.full((n,), l))
    print(f'{st:12s} one look {100 * base:.1f} | after a second look:', res, flush=True)
