"""Which number should be shown as the predicted IoU after replies?  The region is chosen as always (a reply leaves contradicting stops a tenth). Its value is read (look) in the belief of its own look or (all) in the average belief, with
replies counted less: the contradicting stops keep the weight c.   usage: caution.py S READER STAGE2 SET [max objects] [questions]      also prints how often a true reply contradicts the best stop, and what the promised gain is worth"""
import sys, os, time; S, rd, s2, st = sys.argv[1:5]; mx = int(sys.argv[5]) if len(sys.argv) > 5 else 200; nq = int(sys.argv[6]) if len(sys.argv) > 6 else 5; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); os.environ.setdefault('KK_ROOT', S + '/r3work')
import numpy as np, torch, engine9 as e9, sets5, looks; torch.cuda.set_per_process_memory_fraction(.3); t0 = time.time(); dev = 'cuda'; CS = (.1, .2, .3, .4, .5)
imgs, im, cen, masks, grp, g0 = looks.base(S, st); sel = np.sort(np.random.default_rng(3).permutation(len(im))[:mx]); M = [(np.asarray(masks(j)[0]) > 0).astype(np.int8) for j in sel]; im = np.asarray(im)[sel]; m = e9.Model(S, rd, s2); g = {}
for j in range(len(M)): g.setdefault((imgs[im[j]].shape[:2], M[j].shape), []).append(j)
U = np.zeros((len(M), nq + 1)); V = np.zeros((len(M), nq + 1, 1 + 2 * len(CS))); Y = np.zeros((len(M), nq, 4))
for (sh, ms), q in g.items():
    for a in range(0, len(q), 12):
        js = q[a:a + 12]; s = m.start(imgs, im[js], [[(float(cen[sel[j]][0]), float(cen[sel[j]][1]), 1)] for j in js]); b = torch.arange(len(js), device=dev)
        for k in range(nq + 1):
            A, o = m.answer(s, ms); U[js, k] = [sets5.iou(x, M[j]) for x, j in zip(A.cpu().numpy(), js)]; V[js, k, 0] = o['value'].cpu().numpy(); l, t = o['look'], o['stop']; ks, zo = o['ks'], o['zo']; area = (ks.float() / zo[:, None].float() ** 2).reshape(-1); La = torch.minimum(area[:, None], area[None]) / torch.maximum(area[:, None], area[None])
            for i, c in enumerate(CS):
                e9.DOUBT = c; p2, p, Lam, u = m.informed(s, o['rd'], o['v0'], ks); ch = (p2.sum(2) / p.sum(2).clamp_min(1e-9))[b, l].clamp_min(1e-9); V[js, k, 1 + i] = (u[b, l, t] / ch).clamp(max=1).cpu().numpy(); P = p2.reshape(len(js), -1); V[js, k, 1 + len(CS) + i] = ((P * La[l * ks.shape[1] + t]).sum(1) / P.sum(1).clamp_min(1e-9)).clamp(max=1).cpu().numpy()
            e9.DOUBT = .1
            if k == nq: break
            pts, py, v0, v1 = m.ask(s, o['rd'], o['v0'], ks); some = py > 0; xy = pts.cpu().numpy(); yes = np.array([M[j][min(int(y * ms[0]), ms[0] - 1), min(int(x * ms[1]), ms[1] - 1)] == 1 for (x, y), j in zip(xy, js)]); m.reply(s, pts, yes, some); Y[js, k] = np.stack([py, yes, v0, v1], 1)
np.savez(f'{S}/r5/exp/caution_{st}.npz', U=U, V=V, Y=Y, im=im); nm = ['now'] + [f'look{c}' for c in CS] + [f'all{c}' for c in CS]; print(f'{st} {len(U)} objects {time.time() - t0:.0f}s | true IoU after 0..{nq} replies', (100 * U.mean(0)).round(1).tolist())
for i, n in enumerate(nm): print(f'   {n:8s} value', (100 * V[:, :, i].mean(0)).round(1).tolist(), '| mean distance to the IoU', (100 * np.abs(V[:, :, i] - U).mean(0)).round(1).tolist(), '| correlation', [round(float(np.corrcoef(V[:, k, i], U[:, k])[0, 1]), 2) for k in range(nq + 1)])
print('   promised gain', (100 * (Y[..., 3] - Y[..., 2]).mean(0)).round(1).tolist(), 'true gain', (100 * np.diff(U, axis=1).mean(0)).round(1).tolist(), '| share of questions with a promised gain below .001:', ((Y[..., 3] - Y[..., 2]) < 1e-3).mean(0).round(2).tolist(), 'IoU change there', [round(100 * float(np.diff(U, axis=1)[:, k][(Y[:, k, 3] - Y[:, k, 2]) < 1e-3].mean()), 2) if ((Y[:, k, 3] - Y[:, k, 2]) < 1e-3).any() else None for k in range(nq)], flush=True)
