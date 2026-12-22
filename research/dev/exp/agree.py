"""Does the released file give the same answers as the research engine?   agree.py CHECKPOINT part nparts [detail]      (CPU only)
Sequences of simulated corrections on DAVIS training frames, plus the awkward ones: the same click twice, a click far away, a click at the border."""
import sys; S = '<WORK>'; sys.path.insert(0, S + '/r5/rev/release')
from common import *
import glob, engine9 as e9, sets5
ck, part, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); det = int(sys.argv[4]) if len(sys.argv) > 4 else 0
a = release(ck); a.detail = det; b = research(ck); b.detail = det; D = S + '/r3work/data/DAVIS'; seqs = sorted(glob.glob(D + '/JPEGImages/480p/*')); names = [l.strip() for l in open(D + '/ImageSets/2017/train.txt')] if os.path.exists(D + '/ImageSets/2017/train.txt') else [os.path.basename(q) for q in seqs]
bad = tot = 0; worst = 0.
for i, nm in enumerate(names):
    if i % n != part: continue
    I = cv2.cvtColor(cv2.imread(f'{D}/JPEGImages/480p/{nm}/00000.jpg'), cv2.COLOR_BGR2RGB); from PIL import Image; G = np.array(Image.open(f'{D}/Annotations/480p/{nm}/00000.png')); ob = [v for v in np.unique(G) if v not in (0, 255)]
    g = (G == ob[i % len(ob)]).astype(np.int8); kind = i % 4; ckr = sets5.Clicker(g); c0 = ckr.next(np.zeros(g.shape, bool)); cl = e9.frac(c0, g.shape); sc = a.look(I, cl[:2]); st = b.start([I], [0], [[cl]])
    for k in range(4):
        A = sc.answer(); M, o = b.answer(st, I.shape[:2]); M = M[0].numpy(); d = int((A.mask != M).sum()); e = abs(float(A.value) - float(o['value'][0])); tot += 1; bad += d > 0 or e > 1e-4; worst = max(worst, e)
        if d or e > 1e-4: print(nm, 'click', k + 1, 'kind', kind, 'pixels', d, 'value', e, flush=True)
        if k == 3: break
        if kind == 1 and k == 0: new = (cl[0], cl[1], 1)                                  # the same place again
        elif kind == 2 and k == 0: new = (.02, .02, 0)                                    # far away, outside
        elif kind == 3 and k == 0: new = (1., .5, 1)                                      # on the border of the frame
        else: new = e9.frac(ckr.next(M), g.shape)
        sc.click(new[:2], bool(new[2])); b.click(st, [(min(new[0], 1 - 1e-6), min(new[1], 1 - 1e-6), new[2])])
    al = sc.alternatives(3); X, v = b.several(st, I.shape[:2], m=3); X = X[:, 0].numpy(); dd = [int((q.mask != x).sum()) for q, x in zip(al, X)]; tot += 1; bad += any(dd)
    if any(dd): print(nm, 'alternatives', dd, flush=True)
print(f'part {part} detail {det}: {tot} comparisons, {bad} different, largest value difference {worst:.1e}', flush=True)
