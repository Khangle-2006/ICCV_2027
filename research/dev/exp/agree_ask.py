"""Questions: does the released file ask the same points and give the same answers as the research engine?   agree_ask.py CHECKPOINT part nparts [detail]      (CPU only)"""
import sys; S = '<WORK>'; sys.path.insert(0, S + '/r5/rev/release')
from common import *
import glob, engine9 as e9, sets5; from PIL import Image
ck, part, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); det = int(sys.argv[4]) if len(sys.argv) > 4 else 0
a = release(ck); a.detail = det; b = research(ck); b.detail = det; D = S + '/r3work/data/DAVIS'; names = [os.path.basename(q) for q in sorted(glob.glob(D + '/JPEGImages/480p/*'))]
names = [m for m in names if os.path.exists(f'{D}/Annotations/480p/{m}/00000.png')][:48]; bad = tot = 0; w = [0., 0.]; up = []
for i, nm in enumerate(names):
    if i % n != part: continue
    I = cv2.cvtColor(cv2.imread(f'{D}/JPEGImages/480p/{nm}/00000.jpg'), cv2.COLOR_BGR2RGB); G = np.array(Image.open(f'{D}/Annotations/480p/{nm}/00000.png')); ob = [v for v in np.unique(G) if v not in (0, 255)]; g = (G == ob[i % len(ob)]).astype(np.int8); cl = e9.frac(sets5.Clicker(g).next(np.zeros(g.shape, bool)), g.shape); sc = a.look(I, cl[:2]); st = b.start([I], [0], [[cl]]); u = []
    for k in range(4):
        A = sc.answer(); M, o = b.answer(st, I.shape[:2]); M = M[0].numpy(); d = int((A.mask != M).sum()); e = abs(A.value - float(o['value'][0])); u.append(sets5.iou(M, g)); tot += 1; w[0] = max(w[0], e)
        if k == 3: bad += d > 0 or e > 1e-4; break
        q = sc.ask(); pts, py, v0, v1 = b.ask(st, o['rd'], o['v0'], o['ks'])
        if q is None: bad += d > 0 or e > 1e-4 or py[0] > 0; print(nm, 'nothing to ask after', k, 'research chance', float(py[0]), flush=True); break
        f = max(abs(q.xy[0] - float(pts[0, 0])), abs(q.xy[1] - float(pts[0, 1])), abs(q.yes - float(py[0])), abs(q.now - float(v0[0])), abs(q.after - float(v1[0]))); w[1] = max(w[1], f); bad += d > 0 or e > 1e-4 or f > 1e-4
        if d or e > 1e-4 or f > 1e-4: print(nm, 'question', k + 1, 'pixels', d, 'value', e, 'question', f, flush=True)
        yes = bool(g[min(int(q.xy[1] * g.shape[0]), g.shape[0] - 1), min(int(q.xy[0] * g.shape[1]), g.shape[1] - 1)] == 1); sc.reply(q, yes); b.reply(st, pts, [yes])
    up.append(u + u[-1:] * (4 - len(u)))
print(f'part {part} detail {det}: {tot} comparisons, {bad} different, largest difference: value {w[0]:.1e}, question {w[1]:.1e} | IoU after 0..3 questions', np.round(np.mean(up, 0), 3).tolist(), flush=True)
