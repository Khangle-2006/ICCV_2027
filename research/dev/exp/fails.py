"""contact sheet of wrong answers on a dev set: blue = answer, green outline = annotation, orange dot = poke"""
import sys, os; S, rd, s2, st, out = sys.argv[1:6]; sys.path.insert(0, S + '/r5/code'); os.environ.setdefault('KK_ROOT', S + '/r3work'); import numpy as np, torch, cv2, engine9 as e9, looks, sets5; torch.cuda.set_per_process_memory_fraction(.25)
imgs, im, cen, masks, grp, g0 = looks.base(S, st); sel = np.random.default_rng(7).permutation(len(im))[:160]; m = e9.Model(S, rd, s2); T = []; R = []
for js in e9.batches(imgs, [im[j] for j in sel], m.ps, bs=12):
    js = sel[js]; sh = [(np.asarray(masks(j)[0]) > 0) for j in js]
    for j, g in zip(js, sh):
        x = m.start(imgs, [im[j]], [[(float(cen[j][0]), float(cen[j][1]), 1)]]); P, o = m.answer(x, g.shape); p = P[0].cpu().numpy(); u = (p & g).sum() / max((p | g).sum(), 1); R.append(u)
        if u >= .5: continue
        I = cv2.resize(imgs[im[j]], g.shape[::-1]); d = I.astype(float); d[p] = d[p] * .5 + np.array([37, 125, 224]) * .5; d = d.clip(0, 255).astype(np.uint8).copy(); w = 300; f = w / d.shape[1]; d = cv2.resize(d, (w, round(d.shape[0] * f)), interpolation=cv2.INTER_AREA); c, _ = cv2.findContours(cv2.resize(g.astype(np.uint8), d.shape[1::-1], interpolation=cv2.INTER_NEAREST), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(d, c, -1, (0, 220, 60), 2, cv2.LINE_AA); cv2.circle(d, (int(cen[j][0] * d.shape[1]), int(cen[j][1] * d.shape[0])), 5, (255, 120, 0), -1); t = np.full((320, w, 3), 255, np.uint8); d = d[:300]; t[:d.shape[0]] = d; cv2.putText(t, f'IoU {u:.2f} val {float(o["value"][0]):.2f} look {int(o["look"][0])}', (4, 316), cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 0, 0), 1, cv2.LINE_AA); T.append(t)
    if len(T) >= 24: break
T = T[:24]; T += [np.full_like(T[0], 255)] * (-len(T) % 6); cv2.imwrite(out, cv2.cvtColor(np.concatenate([np.concatenate(T[a:a + 6], 1) for a in range(0, len(T), 6)]), cv2.COLOR_RGB2BGR)); print(st, 'shown', len(T), 'of', len(R), 'pokes', round(float(np.mean(R)), 3))
