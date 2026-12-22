"""One click per object for every set: images, image of every object, masks (int8: 1 object, 0 rest, -1 ignored), clicks (x, y, 1) as fractions, group of every object. The same objects and clicks as in score9.py and ask9.py."""
import os, numpy as np, engine9 as e9, sets5
DEVS, MORE = ('davis_train', 'spelke_dev', 'coco_dev'), ('cocopan_dev', 'pin_train', 'fbms_train', 'motion_dev', 'pin2_train', 'spelke_offdev')
inner = lambda m_: e9.frac(sets5.Clicker(m_).next(np.zeros(m_.shape, bool)), m_.shape)


def load(S, st, mx=10 ** 9):
    assert st in DEVS + MORE or os.environ.get('SEALED') == 'open', 'sealed set'
    if st in DEVS: import looks; I, im, cen, masks, grp, g0 = looks.base(S, st); sel = np.sort(np.random.default_rng(3).permutation(len(im))[:mx]); im = np.asarray(im)[sel]; return I, im, [(np.asarray(masks(j)[0]) > 0).astype(np.int8) for j in sel], [(float(cen[j][0]), float(cen[j][1]), 1) for j in sel], im
    if st.startswith('spelke'): import official; D = official.load(S, {'spelke': 'test', 'spelke_all': 'all', 'spelke_offdev': 'dev'}[st]); D = [D[i] for i in np.sort(np.random.default_rng(3).permutation(len(D))[:mx])]; im = np.concatenate([[k] * len(d[2]) for k, d in enumerate(D)]); return [d[1] for d in D], im, [m_.astype(np.int8) for d in D for m_ in d[2]], [((float(np.clip(round(c[0]), 0, 255)) + .5) / 256, (float(np.clip(round(c[1]), 0, 255)) + .5) / 256, 1) for d in D for c in d[3]], im
    if st.startswith('motion'): import motset; I, im, M, cen, grp = motset.load(S, st.split('_')[1], mx=mx if mx < 10 ** 9 else None); return I, im, M, [(float(c[0]), float(c[1]), 1) for c in cen], grp
    if st.startswith('pin2'): import pinpairs; I, im, M, cen, grp = pinpairs.load(st.split('_')[1], mx); return I, im, M, [(float(c[0]), float(c[1]), 1) for c in cen], grp
    if st.startswith('fbms'): import fbms; L = []; I, M, K, C = fbms.load('Trainingset' if st.endswith('train') else 'Testset', 3, L); im, grp = K[:, 0], C
    elif st.startswith('pin'): import pin; I, im, M, _, grp = pin.load(st.split('_')[1], mx)
    elif st.startswith('cocopan'): import cocopan; I, im, M, _, grp = cocopan.load(S, min(mx, 5000), use_dev=st.endswith('dev'))
    else: I, M, _ = sets5.load(st, mx); im = np.arange(len(I)); grp = im
    return I, im, M, [inner(m_) for m_ in M], grp
