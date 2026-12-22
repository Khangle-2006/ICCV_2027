"""The anchor frames of a training part once more, cut from the original clips at 512 x 512 (same clip, same moment, same centre crop as the 256 x 256 frames; the
motion labels stay as they are). Clips smaller than that are enlarged, so their frames stay as soft as they are.   usage: sharp.py S CLIPDIR PART [workers]   (CPU only; env T0: the moments of the anchors in a clip, 3,9,15,21 for the household videos)"""
import sys, os, subprocess, time; from concurrent.futures import ThreadPoolExecutor; import numpy as np, cv2
S, CD, p = sys.argv[1:4]; NW = int(sys.argv[4]) if len(sys.argv) > 4 else 16; N = 512; T0 = tuple(float(v) for v in os.environ.get('T0', '1.0,5.5').split(',')); root = S if p[0] == 'p' else '<LIGH_BIG>/data'; z = np.load(f'{root}/r4/k400/{p}_meta.npz'); ok, clip, files = z['ok'], z['clip'], z['files']; old = np.load(f'{root}/r4/k400/{p}_img.npy', mmap_mode='r'); out = f'<LIGH_BIG>/data/r4/k400/{p}_img{N}.npy'; where = {}
for r, _, fs in os.walk(CD): where.update({f: os.path.join(r, f) for f in fs if f.endswith('.mp4')})
I = np.lib.format.open_memmap(out + '.tmp.npy', mode='w+', dtype=np.uint8, shape=(len(ok), N, N, 3)); t0 = time.time()


def one(i):
    if not ok[i]: return 0, 0., 0
    f = where.get(str(files[clip[i]]));
    if f is None: return 2, 0., 0
    vf = f"fps=12,scale='if(gt(iw,ih),-2,{N})':'if(gt(iw,ih),{N},-2)':flags=area,crop={N}:{N}"; v = cv2.VideoCapture(f); h = min(int(v.get(3)), int(v.get(4))); v.release()
    if h < N: vf = vf.replace('flags=area', 'flags=bicubic')
    o = subprocess.run(['ffmpeg', '-v', 'error', '-threads', '1', '-ss', str(T0[i % len(T0)]), '-i', f, '-t', '1.8', '-vf', vf, '-frames:v', '9', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=90).stdout
    if len(o) < 9 * N * N * 3: return 2, 0., h
    a = np.frombuffer(o, np.uint8)[8 * N * N * 3:9 * N * N * 3].reshape(N, N, 3); I[i] = a; return 1, float(np.abs(cv2.resize(a, (256, 256), interpolation=cv2.INTER_AREA).astype(int) - old[i]).mean()), h


with ThreadPoolExecutor(NW) as ex: R = list(ex.map(one, range(len(ok))))
I.flush(); s = np.array([r[0] for r in R]); d = np.array([r[1] for r in R]); h = np.array([r[2] for r in R]); bad = np.flatnonzero((s == 2) | (d > 12))
for i in bad: I[i] = cv2.resize(old[i], (N, N), interpolation=cv2.INTER_CUBIC)          # not found or not the same picture: the old frame, enlarged
I.flush(); del I; os.replace(out + '.tmp.npy', out); np.savez(out.replace('.npy', '_info.npz'), status=s, diff=d, side=h); print(p, 'frames', int((s == 1).sum()), 'of', int(ok.sum()), '| not the same picture', len(bad), '| mean difference at 256 px', round(float(d[s == 1].mean()), 2), 'grey levels, 99 %', round(float(np.quantile(d[s == 1], .99)), 2), '| short side at least 512:', round(float((h[s == 1] >= 512).mean()), 2), f'{time.time() - t0:.0f}s', flush=True)
