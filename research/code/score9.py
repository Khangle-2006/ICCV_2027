"""One poke per object: IoU of the answer (tokens, pixels) and of the best of M different answers (env M, default 3).   usage: score9.py S READER STAGE2 SET [part nparts]
SET: davis_train spelke_dev coco_dev cocopan_dev pin_train fbms_train motion_dev motion_home (dev) | motion_test fbms_test pin_val cocopan grabcut berkeley davis345 sbd (sealed: need SEALED=open).  env MAX, TAG, BS, FRAC"""
import sys, os, time; S, rd, s2, st = sys.argv[1:5]; part, np_ = (int(sys.argv[5]), int(sys.argv[6])) if len(sys.argv) > 6 else (0, 1); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); OUT = os.environ.get('RES', S + '/r5'); os.environ.setdefault('KK_ROOT', S + '/r3work'); mx = int(os.environ.get('MAX', {'cocopan': 1000}.get(st, 10 ** 9)))
import numpy as np, torch, cv2, engine9 as e9, sets5; torch.cuda.set_per_process_memory_fraction(float(os.environ.get('FRAC', '.35'))); t0 = time.time(); DEVS = ('davis_train', 'spelke_dev', 'coco_dev'); MORE = ('cocopan_dev', 'pin_train', 'pinpub_train', 'fbms_train', 'motion_dev', 'motion_home'); assert st in DEVS + MORE or os.environ.get('SEALED') == 'open', 'sealed set'


def data():
    """-> images, image of every object, masks (int8: 1 object, 0 rest, -1 ignored), pokes (x, y) as fractions or None, group of every object for the averages"""
    if st in DEVS: import looks; imgs, im, cen, masks, grp, g0 = looks.base(S, st); sel = np.sort(np.random.default_rng(3).permutation(len(im))[:mx]); M = [(np.asarray(masks(j)[0]) > 0).astype(np.int8) for j in sel]; return imgs, np.asarray(im)[sel], M, np.asarray(cen)[sel], np.asarray(grp)[sel]
    if st.startswith('motion'): import motset; return motset.load(S, st.split('_')[1], mx=mx)
    if st.startswith('fbms'): import fbms; L = []; I, M, K, C = fbms.load('Trainingset' if st.endswith('train') else 'Testset', 3, L); assert not L and len(set(C)) == (29 if st.endswith('train') else 30), (L[:5], len(set(C))); return I, K[:, 0], M, None, C
    if st.startswith('pin'): import pin; return pin.load(st.split('_')[1], mx, public=st.startswith('pinpub'))            # pinpub: parts counted as in the public UnSAMv2 loader
    if st.startswith('cocopan'): import cocopan; return cocopan.load(S, min(mx, 5000), use_dev=st.endswith('dev'))
    I, M, g = sets5.load(st, mx); return I, np.arange(len(I)), M, None, np.arange(len(I))


I, im, M, cen, grp = data(); n = len(M)
js = np.arange(n)[part::np_]; m = e9.Model(S, rd, None if s2 == 'none' else s2); NM = int(os.environ.get('M', {'cocopan': 6, 'cocopan_dev': 6, 'pin_val': 10, 'pinpub_val': 10}.get(st, 3))); R = np.zeros((len(js), NM + 2), np.float32); pos = {j: i for i, j in enumerate(js)}
ck = {j: (sets5.Clicker(M[j]).next(np.zeros(M[j].shape, bool)) if cen is None else None) for j in js}; g = {}
for j in js: g.setdefault((I[im[j]].shape[:2], M[j].shape), []).append(j)
B = int(os.environ.get('BS', 12)); done = 0
for (sh, ms), q in g.items():
    for a in range(0, len(q), B):
        b = q[a:a + B]; pk = [[(float(cen[j][0]), float(cen[j][1]), 1)] if cen is not None else [e9.frac(ck[j], ms)] for j in b]; s = m.start(I, im[b], pk); X, v = m.several(s, ms, m=NM); T, o = m.answer(s, ms, token=True); X, T = X.cpu().numpy(), T.cpu().numpy()
        for i, j in enumerate(b): u = [sets5.iou(x[i], M[j]) for x in X]; R[pos[j]] = [sets5.iou(T[i], M[j]), *np.maximum.accumulate(u), float(o['value'][i])]
        done += len(b)
tag = os.environ.get('TAG', f'{rd}+{s2}'); gr = np.asarray(grp)[js]; np.savez(f'{OUT}/one_{st}_{tag}_p{part}.npz', R=R, js=js, group=gr); kinds = {'pin': ['part', 'whole'], 'coc': ['', 'thing', 'stuff']}.get(st[:3], ['']) if st not in DEVS else ['']
for kd in kinds: r = R[[str(q).startswith(kd) for q in gr]]; w = (np.mean([r[gr == c].mean(0) for c in np.unique(gr)], 0) if st.startswith(('fbms', 'motion')) else r.mean(0)) * 100; print(f'{st:12s}{kd:6s} {tag:24s} N {len(r)} tokens {w[0]:.1f} pixels {w[1]:.1f} best of 2 {w[2]:.1f} of 3 {w[3]:.1f} of {NM} {w[NM]:.1f} | predicted {w[-1]:.1f} | {time.time() - t0:.0f}s', flush=True)
