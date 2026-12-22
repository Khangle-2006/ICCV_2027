"""Embeddings of SAM ViT-B for every image of a set, on the GPU, kept on disk for sam_one.py (half precision on the GPU; COMPARE=1: only compare with the embeddings that are there already).
usage: sam_feat.py S SET...     SET as in score9.py | spelke_off | click:SET       env MAX (objects, as in the scoring run), SAM_SIDE, FRAC, SEALED"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import HERE, ROOT, BIG
import sys, os, time; S = sys.argv[1]; sets = sys.argv[2:]; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.argv = [sys.argv[0], S, 'none']; import numpy as np, torch, sam_one, sets5, hashlib; torch.cuda.set_per_process_memory_fraction(float(os.environ.get('FRAC', '.2'))); t0 = time.time(); DEVS = ('davis_train', 'spelke_dev', 'coco_dev'); MORE = ('cocopan_dev', 'pin_train', 'pinpub_train', 'fbms_train', 'motion_dev')


def images(st, mx):
    """the images that the objects of the scoring run lie on, loaded by the same functions"""
    st = st.replace('click:', ''); assert st in DEVS + MORE or os.environ.get('SEALED') == 'open', 'sealed set'
    if st == 'spelke_off': import official; return [d[1] for d in official.load(S, os.environ.get('WHICH', 'all'))]
    if st in DEVS: import looks; I, im, *_ = looks.base(S, st); sel = np.sort(np.random.default_rng(3).permutation(len(im))[:mx]); return [I[i] for i in np.unique(np.asarray(im)[sel])]
    if st.startswith('motion'): import motset; return motset.load(S, st.split('_')[1], mx=mx)[0]
    if st.startswith('fbms'): import fbms; L = []; return fbms.load('Trainingset' if st.endswith('train') else 'Testset', 3, L)[0]
    if st.startswith('pin'): import pin; return pin.load(st.split('_')[1], mx, public=st.startswith('pinpub'))[0]
    if st.startswith('cocopan'): import cocopan; return cocopan.load(S, min(mx, 5000), use_dev=st.endswith('dev'))[0]
    return sets5.load(st, mx)[0]


if __name__ == '__main__':
    m = sam_one.SamModel(); cmp_ = bool(int(os.environ.get('COMPARE', 0)))
    for st in sets:
        st, _, mx = st.partition('@'); I = images(st, int(mx) if mx else 10 ** 9); n = new = 0; W = []; t1 = time.time()
        for img in I:
            f = f'{sam_one.KEEP}/{hashlib.sha1(np.ascontiguousarray(img).tobytes() + repr(img.shape).encode()).hexdigest()}.npy'; n += 1
            if os.path.exists(f) != cmp_: continue
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16): y = m.tf.apply_image(sam_one.e9.plain(img, sam_one.SIDE) if sam_one.SIDE else img); e = m.net.image_encoder(m.net.preprocess(torch.as_tensor(y, device='cuda').permute(2, 0, 1)[None].float()))[0].float().cpu().numpy()
            if cmp_: q = np.load(f); W.append(np.linalg.norm(e - q) / np.linalg.norm(q)); continue
            assert np.isfinite(e).all(); np.save(f'{f}.{os.getpid()}.tmp.npy', e); os.replace(f'{f}.{os.getpid()}.tmp.npy', f); new += 1
        print(f'{st}: {n} images, {new} new' + (f', {len(W)} compared: relative difference {np.mean(W):.4f}, largest {np.max(W):.4f}' if W else ''), f'| {time.time() - t1:.0f}s, peak {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB', flush=True)
