"""Released file against the research engine on full-size DAVIS frames (CPU): looks taken, answer, three alternatives, three questions with replies, a correction click.   agree9.py CHECKPOINT part nparts"""
import os, sys, warnings, glob; os.environ['CUDA_VISIBLE_DEVICES'] = ''; warnings.filterwarnings('ignore'); S = '<WORK>'; sys.path[:0] = ['<ROOT>/code', S + '/r5/code', '<ROUND4>/research']
import numpy as np, cv2, torch; from PIL import Image; torch.set_num_threads(1); cv2.setNumThreads(1); torch.cuda.set_per_process_memory_fraction = lambda *a, **k: None; import ligh
ck, part, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); BB = '<LIGH_BIG>/weights/dinov3_vitsplus16.safetensors'; a = ligh.LIGH.load(ck, BB, device='cpu')
argv = sys.argv; sys.argv = ['x', S, 'x', '0', 'x']; import gh, nets4, nets9, reader9, engine9 as e9, backbones, stage9, engine, sets5; sys.argv = argv
for m in (reader9, e9, stage9, engine): m.dev = 'cpu'
c = torch.load(ck, map_location='cpu', weights_only=True); k = c['config']; R = dict(c['reader'], null=torch.zeros(128)); G = dict(c['springs'], loga=torch.zeros(())); f1, f2 = (f'{S}/r5/exp/_{x}_{os.getpid()}.pt' for x in ('reader', 'across'))
torch.save(dict(sd=[R, G], args=dict(backbone=k['backbone'], extra='+'.join(str(v) for v in k['extra']), d=128, trunk=2, layers=3, rho=k['rho'], beta=k['beta'], share=int(k['shared']), gamma=.5)), f1); torch.save(dict(sd=dict(c['across'], mask=torch.zeros(128)), args=dict(d=128, layers=3), legible=k['legible']), f2); b = e9.Model(S, f1, f2); os.remove(f1); os.remove(f2); b.detail = k['detail']; b.tau = 0.
D = S + '/r3work/data/DAVIS'; names = [os.path.basename(q) for q in sorted(glob.glob(D + '/JPEGImages/480p/*'))]; names = [m for m in names if os.path.exists(f'{D}/Annotations/480p/{m}/00000.png')][:48]; T = dict(looks=0, mask=0, value=0., alternatives=0, question=0., answers=0, pokes=0, taken=0)
for i, nm in enumerate(names):
    if i % n != part: continue
    I = cv2.cvtColor(cv2.imread(f'{D}/JPEGImages/480p/{nm}/00000.jpg'), cv2.COLOR_BGR2RGB); A_ = np.array(Image.open(f'{D}/Annotations/480p/{nm}/00000.png')); ob = [v for v in np.unique(A_) if v not in (0, 255)]; g = (A_ == ob[i % len(ob)]).astype(np.int8); ck_ = sets5.Clicker(g); cl = e9.frac(ck_.next(np.zeros(g.shape, bool)), g.shape); T['pokes'] += 1
    def check(tag):
        x = sc.answer(); M, o = b.answer(st, I.shape[:2]); d = int((x.mask != M[0].numpy()).sum()); e = abs(x.value - float(o['value'][0])); T['mask'] += d > 0; T['value'] = max(T['value'], e); T['answers'] += 1; s1 = [l is not None for l in sc.looks]; s2 = b.looks(st, o['rd'])[0].tolist(); T['looks'] += s1 != s2; T['taken'] += sum(s1) * (tag == 'first')
        if d or e > 1e-4 or s1 != s2: print(nm, tag, 'pixels', d, 'value', round(e, 6), 'looks', s1, s2, flush=True)
        return o, M[0].numpy()
    sc = a.look(I, cl[:2]); st = b.start([I], [0], [[cl]]); o, M = check('first')
    X = sc.alternatives(4); Y = b.several(st, I.shape[:2], 4)[0][:, 0].numpy(); d = [int((x.mask != y).sum()) for x, y in zip(X, Y)]; T['alternatives'] += any(d)
    if any(d): print(nm, 'alternatives', d, flush=True)
    for q_ in range(5):
        q = sc.ask(); pts, py, v0, v1 = b.ask(st, o['rd'], o['v0'], o['ks'])
        if q is None: T['none'] = T.get('none', 0) + 1; T['question'] = max(T['question'], float(py[0])); break
        f = max(abs(q.xy[0] - float(pts[0, 0])), abs(q.xy[1] - float(pts[0, 1])), abs(q.yes - float(py[0])), abs(q.gain - float(v1[0]) + float(v0[0]))); T['question'] = max(T['question'], f)
        if f > 1e-4: print(nm, 'question', q_ + 1, f, q, pts[0].tolist(), float(py[0]), float(v1[0] - v0[0]), flush=True)
        yes = bool(g[min(int(q.xy[1] * g.shape[0]), g.shape[0] - 1), min(int(q.xy[0] * g.shape[1]), g.shape[1] - 1)] == 1); sc.reply(q, yes); b.reply(st, pts, [yes]); o, M = check(f'reply {q_ + 1}')
    sc = a.look(I, cl[:2]); st = b.start([I], [0], [[cl]]); M = b.answer(st, I.shape[:2])[0][0].numpy()
    for q_ in range(2): f = e9.frac(ck_.next(M), g.shape); sc.click(f[:2], inside=bool(f[2])); b.click(st, [f]); o, M = check(f'click {q_ + 2}')
print(f'part {part}:', T, flush=True)
