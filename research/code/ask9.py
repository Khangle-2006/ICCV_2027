"""Yes/no questions.   usage: ask9.py S READER STAGE2 SET N [max objects]     env WAYS=cut,half,random,click,user,set   TAG, BS, FRAC, PART=i/n
After the first click the model itself picks a point; the truth only says whether that point belongs to the object.
cut: the point with the highest expected IoU after the reply, under the average belief of the looks taken; the belief is cut there (no network is run); own: the same under the belief of the trusted look alone; half: the known rule, the point that splits the belief most evenly (of equal ones the innermost); mid: the same, but of rings that split it alike the middle one, as in cut; click: the reply is given to the model as a positive or negative click; random: like cut, but the question is about a random
token that the belief does not decide; user: the usual simulated user, who sees the answer and clicks the middle of its largest error; set: the best of the first 1, 2, 4, ... 2^N answers.
SET: davis_train spelke_dev coco_dev motion_dev | spelke (400 images not used in development, every poke against its own segment) motion_test grabcut berkeley davis345 sbd (sealed)"""
import sys, os, time; S, rd, s2, st, n = sys.argv[1:6]; n = int(n); mx = int(sys.argv[6]) if len(sys.argv) > 6 else 10 ** 9; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); OUT = os.environ.get('RES', S + '/r5'); os.environ.setdefault('KK_ROOT', S + '/r3work')
import numpy as np, torch, cv2, engine9 as e9, sets5; torch.cuda.set_per_process_memory_fraction(float(os.environ.get('FRAC', '.3'))); t0 = time.time(); assert st in ('davis_train', 'spelke_dev', 'coco_dev', 'motion_dev') or os.environ.get('SEALED') == 'open', 'sealed set'
inner = lambda m_: e9.frac(sets5.Clicker(m_).next(np.zeros(m_.shape, bool)), m_.shape)
if st in ('davis_train', 'spelke_dev', 'coco_dev'): import looks; I, im, cen, masks, grp, g0 = looks.base(S, st); sel = np.sort(np.random.default_rng(3).permutation(len(im))[:mx]); M = [(np.asarray(masks(j)[0]) > 0).astype(np.int8) for j in sel]; im, C = np.asarray(im)[sel], [(float(cen[j][0]), float(cen[j][1]), 1) for j in sel]; grp = im
elif st == 'spelke': import official; D = official.load(S, 'test'); D = [D[i] for i in np.sort(np.random.default_rng(3).permutation(len(D))[:mx])]; I = [d[1] for d in D]; im = np.concatenate([[k] * len(d[2]) for k, d in enumerate(D)]); M = [m_.astype(np.int8) for d in D for m_ in d[2]]; C = [((float(np.clip(round(c[0]), 0, 255)) + .5) / 256, (float(np.clip(round(c[1]), 0, 255)) + .5) / 256, 1) for d in D for c in d[3]]; grp = im
elif st.startswith('motion'): import motset; I, im, M, cen, grp = motset.load(S, st.split('_')[1], mx=mx); C = [(float(c[0]), float(c[1]), 1) for c in cen]
else: I, M, N = sets5.load(st, mx); im = np.arange(len(I)); C = [inner(m_) for m_ in M]; grp = im
m = e9.Model(S, rd, None if s2 == 'none' else s2); i_, n_ = map(int, os.environ.get('PART', '0/1').split('/')); ways = os.environ.get('WAYS', 'cut,half,random,user,set').split(','); R = {w: np.zeros((len(M), n + 1), np.float32) for w in ways}; Y = np.zeros((len(M), n, 4), np.float32); g = {}; B = int(os.environ.get('BS', 12)); rng = np.random.default_rng(0)
for j in range(i_, len(M), n_): g.setdefault((I[im[j]].shape[:2], M[j].shape), []).append(j)
iou = lambda A, js: [sets5.iou(x, M[j]) for x, j in zip(A.cpu().numpy(), js)]
for (sh, ms), q in g.items():
    for a in range(0, len(q), B):
        js = q[a:a + B]; s0 = m.start(I, im[js], [[C[j]] for j in js]); m.read(s0)
        for w in ways:
            s = m.fork(s0)
            if w == 'set':
                u = np.array([iou(x, js) for x in m.several(s, ms, m=2 ** n)[0]])
                for k in range(n + 1): R[w][js, k] = u[:2 ** k].max(0)
                continue
            ck = [sets5.Clicker(M[j]) for j in js] if w == 'user' else None
            for k in range(n + 1):
                A, o = m.answer(s, ms); R[w][js, k] = iou(A, js)
                if k == n: break
                if w == 'user':
                    if k == 0: [c.next(np.zeros(ms, bool)) for c in ck]
                    m.click(s, [e9.frac(c.next(x), ms) for c, x in zip(ck, A.cpu().numpy())]); continue
                pts, py, v0, v1 = m.ask(s, o['rd'], o['v0'] if w != 'click' else o['v'], o['ks'], random=rng if w == 'random' else None, rule=w if w in ('half', 'mid', 'own') else 'value'); some = py > 0; xy = pts.cpu().numpy(); yes = np.array([M[j][min(int(y * ms[0]), ms[0] - 1), min(int(x * ms[1]), ms[1] - 1)] == 1 for (x, y), j in zip(xy, js)])
                if w == 'click': m.click(s, [(float(x), float(y), int(t)) if a_ else None for (x, y), t, a_ in zip(xy, yes, some)])
                else: m.reply(s, pts, yes, some); Y[js, k] = np.stack([py, yes, v0, v1], 1) if w == 'cut' else Y[js, k]
tag = os.environ.get('TAG', f'{rd}+{s2}'); mine = np.arange(i_, len(M), n_); R = {w: v[mine] for w, v in R.items()}; Y = Y[mine]; grp = np.asarray(grp)[mine]; M = [M[j] for j in mine]; np.savez(f'{OUT}/ask_{st}_{tag}_p{i_}.npz', **R, Y=Y, group=grp, idx=mine); f = lambda r: ([100 * np.mean([r[np.asarray(grp) == c, k].mean() for c in np.unique(grp)]) for k in range(n + 1)] if st.startswith('motion') else (100 * r.mean(0)).tolist())
print(f'{st} {tag}', len(M), 'objects |', ' | '.join(f'{w} ' + ' '.join(f'{v:.1f}' for v in f(R[w])) for w in ways), '| chance of yes', ' '.join(f'{v:.2f}' for v in Y[..., 0].mean(0)), 'true', ' '.join(f'{v:.2f}' for v in Y[..., 1].mean(0)), f'| {time.time() - t0:.0f}s', flush=True)
