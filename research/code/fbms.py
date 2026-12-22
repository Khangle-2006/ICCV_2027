"""FBMS-59: regions that really move together (59 clips). load(split, per) -> images, masks (H x W int8: 1 region, 0 rest), clip of every entry.
Every clip gives at most `per` labelled frames, evenly spaced; every region except the background that covers 0.2 % - 70 % of the frame is one object."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import HERE, ROOT, BIG
import os, re, glob, numpy as np, cv2; D = BIG + '/dl/fbms/x'


def parse(p):
    t = open(p, 'rb').read().decode('latin1').replace('\r', '\n'); n = int(re.search(r'number of regions:\s*(\d+)', t).group(1)); sc = [int(b) for _, b in re.findall(r'Scale of region (\d+):\s*(\d+)', t)]; assert len(sc) == n, p; fr = [(int(a), b.strip(), c.strip()) for a, b, c in re.findall(r'Frame number:\s*(\d+)\s*File name:\s*(\S+)\s*Input file name:\s*(\S+)', t)]; return sc, fr                                                                                # in the order of the file: in two test clips every region is numbered 1


def label(v, f):
    """label image as integers: grey value (pgm) or R*65536 + G*256 + B (ppm)"""
    m = cv2.imread(f'{v}/GroundTruth/{f}', cv2.IMREAD_UNCHANGED)
    if m is None: return None
    return m.astype(np.int64) if m.ndim == 2 else (m[..., 2].astype(np.int64) << 16 | m[..., 1].astype(np.int64) << 8 | m[..., 0].astype(np.int64))


def frame(v, name, num):
    """the jpg of a labelled frame: same stem as the input file name"""
    s = os.path.splitext(name)[0]; p = f'{v}/{s}.jpg'; return p if os.path.isfile(p) else None


def load(split, per=3, log=None):
    I, M, C, K = [], [], [], []
    for v in sorted(glob.glob(f'{D}/{split}/*')):
        d = glob.glob(f'{v}/GroundTruth/*.dat')
        if not d: continue
        sc, fr = parse(d[0]); q = [fr[i] for i in sorted({int(round(x)) for x in np.linspace(0, len(fr) - 1, per)})]
        for num, gt, inp in q:
            m, p = label(v, gt), frame(v, inp, num)
            if m is None or p is None: log is not None and log.append((os.path.basename(v), gt, inp, m is None, p is None)); continue
            im = cv2.imread(p)[..., ::-1].copy(); assert im.shape[:2] == m.shape, (p, im.shape, m.shape); un = set(np.unique(m)) - set(sc)
            if un and log is not None and np.isin(m, list(un)).mean() > 1e-3: log.append((os.path.basename(v), gt, 'unknown labels', sorted(un)[:4], float(np.isin(m, list(un)).mean())))
            I.append(im)
            for r, s in enumerate(sc[1:], 1):
                a = m == s
                if .002 < a.mean() < .7: M.append(a.astype(np.int8)); K.append((len(I) - 1, r)); C.append(os.path.basename(v))
    return I, M, np.array(K), np.array(C)


if __name__ == '__main__':
    L = []; I, M, K, C = load('Trainingset', 3, L); print('frames', len(I), 'objects', len(M), 'clips', len(set(C)), 'regions', len({(c, r) for c, (_, r) in zip(C, K)}), 'sizes', sorted({i.shape[:2] for i in I})); print('problems', len(L), L[:12]); print('share of frame', np.percentile([m.mean() for m in M], [5, 25, 50, 75, 95]).round(3))
    bg = [parse(glob.glob(f'{v}/GroundTruth/*.dat')[0])[0][0] for v in sorted(glob.glob(D + '/Trainingset/*'))]; print('label of region 0', sorted(set(bg)))
