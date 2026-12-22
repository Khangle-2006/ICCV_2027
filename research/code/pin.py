"""PartImageNet (segmentation version). load('val', mx) -> images, image of every object, masks (int8), pokes None, group ('part' or 'whole' + image).
One object per label of the part map except the background (40) and one per label of the whole-object map except 158; labels below 0.1 % of the image are
dropped; longer side at most 640.   public=True: parts as the public UnSAMv2 loader counts them (label 0 dropped, the background kept as an object, full size,
no size limit), for a number that can stand next to theirs.   `python pin.py look` prints the label format on TRAINING images only."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import HERE, ROOT, BIG
import sys, os, zipfile, json, numpy as np, cv2; P = BIG + '/dl/partimagenet/PartImageNet_Seg.zip'


def names(z, split): return sorted(os.path.splitext(os.path.basename(n))[0] for n in z.namelist() if n.startswith(f'PartImageNet/images/{split}/') and n.endswith('.JPEG'))


def read(z, n, flag): return cv2.imdecode(np.frombuffer(z.read(n), np.uint8), flag)


def load(split='val', mx=10 ** 9, side=640, public=False):
    z = zipfile.ZipFile(P); I, im, M, G = [], [], [], []
    N = names(z, split); side = 10 ** 9 if public else side
    for n in [N[i] for i in np.sort(np.random.default_rng(0).permutation(len(N))[:mx])]:
        x = read(z, f'PartImageNet/images/{split}/{n}.JPEG', cv2.IMREAD_COLOR)[..., ::-1]; s = min(1., side / max(x.shape[:2])); sz = (max(1, round(x.shape[1] * s)), max(1, round(x.shape[0] * s))); k = len(I)
        for kind, d in (('part', split), ('whole', split + '_whole'))[:1 if public else 2]:
            try: a = read(z, f'PartImageNet/annotations/{d}/{n}.png', cv2.IMREAD_UNCHANGED)
            except KeyError: continue
            a = a if a.ndim == 2 else a[..., 0]; assert a.shape == x.shape[:2], n; a = cv2.resize(a, sz, interpolation=cv2.INTER_NEAREST_EXACT); v, c = np.unique(a, return_counts=True); back = {'part': 40, 'whole': 158}[kind]; assert max(v) <= back, (n, kind, max(v))
            for u, m in zip(v, c):
                if (u != 0 if public else (u != back and m / a.size > .001)): M.append((a == u).astype(np.int8)); im.append(k); G.append(f'{kind}/{n}')
        I.append(cv2.resize(x, sz, interpolation=cv2.INTER_AREA) if s < 1 else x.copy())
    return I, np.array(im), M, None, np.array(G)


if __name__ == '__main__':
    z = zipfile.ZipFile(P); N = names(z, 'train')[:6]; print(len(names(z, 'val')))
    for n in N:
        for d in ('train', 'train_whole'): a = read(z, f'PartImageNet/annotations/{d}/{n}.png', cv2.IMREAD_UNCHANGED); v, c = np.unique(a, return_counts=True); print(n, d, a.shape, a.dtype, dict(zip(v.tolist(), (c / a.size).round(3).tolist())), 'corners', a[0, 0], a[-1, -1])
        j = json.loads(z.read(f'PartImageNet/annotations/train/{n}.json')); print('   ', str(j)[:200])
