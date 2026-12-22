"""COCO val2017, every non-crowd panoptic segment (things and stuff), as UnSAM and MoSA score one point.
load(S, mx, seed) -> images, image of every segment, masks (computed when asked for), pokes None, group 'thing/<image>' or 'stuff/<image>'.
The images of our development set are left out (use_dev=True: only those); mx images are drawn at random from the rest."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import HERE, ROOT, BIG
import io, json, zipfile, numpy as np, cv2
PAN = BIG + '/dl/cocopan/panoptic.zip'


class Masks:
    def __init__(s, maps, key): s.maps, s.key = maps, key
    def __len__(s): return len(s.key)
    def __getitem__(s, j): k, i = s.key[j]; return (s.maps[k] == i).astype(np.int8)


def load(S, mx=1000, seed=0, use_dev=False):
    z = zipfile.ZipFile(PAN); J = json.loads(z.read('annotations/panoptic_val2017.json')); thing = {c['id']: c['isthing'] for c in J['categories']}; P = zipfile.ZipFile(io.BytesIO(z.read('annotations/panoptic_val2017.zip'))); V = zipfile.ZipFile(S + '/r4/coco/val2017.zip'); dev = set(np.load(S + '/r4/out/cocodev_raw.npz')['names'].tolist()); name = {i['id']: i['file_name'] for i in J['images']}
    A = [a for a in sorted(J['annotations'], key=lambda a: a['image_id']) if (name[a['image_id']] in dev) == use_dev]; A = [A[i] for i in np.sort(np.random.default_rng(seed).permutation(len(A))[:mx])]; I, M, key, im, G = [], [], [], [], []; where = {n.split('/')[-1]: n for n in P.namelist()}; vw = {n.split('/')[-1]: n for n in V.namelist()}
    for a in A:
        x = cv2.imdecode(np.frombuffer(V.read(vw[name[a['image_id']]]), np.uint8), cv2.IMREAD_COLOR)[..., ::-1].copy(); p = cv2.imdecode(np.frombuffer(P.read(where[a['file_name']]), np.uint8), cv2.IMREAD_COLOR).astype(np.int32); p = p[..., 2] + 256 * p[..., 1] + 65536 * p[..., 0]; assert p.shape == x.shape[:2]; k = len(I); I.append(x); M.append(p)
        for q in a['segments_info']:
            if not q['iscrowd']: key.append((k, q['id'])); im.append(k); G.append(('thing/' if thing[q['category_id']] else 'stuff/') + str(a['image_id']))
    return I, np.array(im), Masks(M, key), None, np.array(G)
