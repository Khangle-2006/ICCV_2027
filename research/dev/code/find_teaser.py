"""Looks for pictures that show the idea: development images of SpelkeBench on which the belief has two or three well separated sizes. Saves the best as a contact sheet.
usage: find_teaser.py S WEIGHTS BACKBONE OUTDIR PART N"""
import sys, os; S, ck, bbf, out, part, n = sys.argv[1:7]; part, n = int(part), int(n); sys.path[:0] = [S + '/r5/code', '<ROOT>/code']; import numpy as np, torch, official, ligh, pickle; torch.set_num_threads(2); D = official.load(S, 'dev'); net = ligh.LIGH.load(ck, bbf, device='cpu'); E = []
for k in range(part, len(D), n):
    key, img, seg, cen = D[k]
    for j in range(min(3, len(seg))):
        c = np.clip(np.round(cen[j]), 0, 255); p = ((c[0] + .5) / 256, (c[1] + .5) / 256); s = net.look(img, p); A = s.alternatives(3); m = [a.mask for a in A]; a = np.array([x.mean() for x in m]); o = np.argsort(a); r = a[o]; inside = [(m[o[0]] & m[o[1]]).sum() / max(1, m[o[0]].sum()), (m[o[1]] & m[o[2]]).sum() / max(1, m[o[1]].sum())]; v, b = s._read(); ar = s.area.cpu().numpy() / (32 * 32); b = (b / b.sum()).cpu().numpy(); near = [float(b[np.abs(np.log(ar / max(x, 1e-6))) < .35].sum()) for x in r]; q = s.ask()
        E.append(dict(key=key, j=j, img=img, poke=p, masks=[m[i] for i in o], area=r, inside=inside, near=near, value=[A[i].value for i in o], q=None if q is None else (q.xy, q.yes, q.gain), gt=seg[j], ar=ar, b=b, v=torch.sigmoid(v).reshape(-1).cpu().numpy()))
pickle.dump(E, open(f'{out}/t{part}.pkl', 'wb')); print(part, len(E))
