"""Further answers from the belief of the trusted look, or from the beliefs of all looks on one scale of sizes (chain level, all development objects).   mix9.py S DEVFILE STAGE2   (through oncpu.py; needs the table of looks9.py)"""
import sys; S, dv, nm = sys.argv[1:4]; sys.path.insert(0, S + '/r5/code'); import torch, numpy as np, engine9 as e9; O = '<LIGH_BIG>/out'; E = torch.load(f'{O}/{dv}.pt', map_location='cpu', weights_only=False); T = torch.load(f'{O}/table_{dv}_{nm}.pt', map_location='cpu', weights_only=False)
for st, d in E.items():
    q = T[st][15].float(); v = torch.logit(q.clamp(1e-6, 1 - 1e-6)) - 100 * 0; I = d['iou'][:, :, 0].float(); g = torch.arange(len(q)); o = {}
    for nme, mix in (('trusted look', False), ('all looks', True)):
        k = e9.Model.gains(None, v, d['ks'], d['zoom'].float(), 8, mix); y = torch.stack([I[g, a, b] for a, b in k]); o[nme] = [round(100 * float(x), 1) for x in y.cummax(0)[0].mean(1)]
    print(st, {n: [v[i] for i in (0, 1, 2, 3, 5, 7)] for n, v in o.items()}, flush=True)
