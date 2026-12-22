"""Closed-form fusion of the looks. Each look gives a belief over ITS stops (non-negative fit q = K w). A belief is a linear functional on
regions, so every look can judge every region of every look:  v_i = sum_l a_l sum_k w_lk IoU(S_i, S_lk).  No second network.
usage: mbr.py S SEED"""
import sys, os; S, sd = sys.argv[1], int(sys.argv[2]); sys.path.insert(0, '<ROUND4>/research')
import numpy as np, torch, fuse8 as f8, overlap8, time; dev = 'cuda'; torch.cuda.set_per_process_memory_fraction(.3)


def nnls(K, y, it=300):
    """non-negative least squares by multiplicative updates (K >= 0, y >= 0). K: L,k,k ; y: n,L,k"""
    KtK = torch.einsum('lki,lkj->lij', K, K); Kty = torch.einsum('lki,nlk->nli', K, y); w = torch.full_like(y, 1 / y.shape[-1])
    for _ in range(it): w = w * Kty / torch.einsum('lij,nlj->nli', KtK, w).clamp_min(1e-9)
    return w


def pick(v, I): n = len(v); b = v.reshape(n, -1).argmax(1); return I.transpose(1, 2).reshape(n, I.shape[2], -1).gather(2, b[:, None, None].expand(-1, I.shape[2], 1))[..., 0].mean(0).cpu().numpy().round(4)


with torch.no_grad():
    for st in ('spelke_dev', 'coco_dev', 'davis_train'):
        t0 = time.time(); d = f8.loadset(S, st, f'r3_order_s{sd}', [1., 1.5, 2., 3.]); n, L, K_ = d['q'].shape; ks = torch.from_numpy(d['ks']).to(dev).float(); K = torch.minimum(ks[:, :, None], ks[:, None]) / torch.maximum(ks[:, :, None], ks[:, None]); q = torch.sigmoid(torch.from_numpy(d['q']).to(dev).float()); cut = torch.from_numpy(d['w'][..., -1]).to(dev) > 0; I = torch.from_numpy(d['iou']).to(dev).float(); live = torch.cat([torch.ones(L, 1, device=dev, dtype=torch.bool), ks[:, 1:] > ks[:, :-1]], 1); ql = q * live
        w = nnls(K * live[:, :, None] * live[:, None] + torch.diag_embed((~live).float()), ql); V = {}; o = {'judged separately': pick(q - 9. * cut, I)}; fin = np.load(f'{S}/r4/looks/final_{st}_G_s{sd}.npz')['all looks'].mean(0); o['second network (released)'] = fin.round(4)
        Vs = {k: [] for k in ('mean of looks', 'cut looks count less', 'own look twice', 'sharp 2', 'sharp 4')}
        for a in range(0, n, 32):
            j = np.arange(a, min(a + 32, n)); G = f8.regions(d, j); B = len(j); wb = w[a:a + 32]; mass = wb.sum(-1, keepdim=True)
            J = G.reshape(B, L * K_, L, K_)                                           # IoU of region i with stop k of look l
            e = torch.einsum('bilk,blk->bil', J, wb); Vs['mean of looks'].append(e.mean(-1)); c = cut[a:a + 32]; wc = (wb * c).sum(-1) / mass[..., 0]; al = (1 - wc).clamp_min(.05); Vs['cut looks count less'].append((e * al[:, None]).sum(-1) / al.sum(-1)[:, None]); own = torch.arange(L, device=dev).repeat_interleave(K_); Vs['own look twice'].append((e.sum(-1) + e.gather(2, own[None, :, None].expand(B, -1, 1))[..., 0]) / (L + 1))
            for s in (2, 4): p = wb ** s; p = p / p.sum(-1, keepdim=True) * mass; Vs[f'sharp {s}'].append((torch.einsum('bilk,blk->bil', J, p) * al[:, None]).sum(-1) / al.sum(-1)[:, None])
        for k, v in Vs.items(): v = torch.cat(v).reshape(n, L, K_); o[k] = pick(v - 9. * cut, I); o[k + ' *'] = pick(v, I)
        print(st, f'{time.time() - t0:.0f}s'); [print(f'    {k:28s}', v) for k, v in o.items()]
