"""The batch makers must give the same pictures (up to resampling) and exactly the same labels whether the frames are 256 x 256 or the same frames enlarged to 512 x 512."""
import sys; S = sys.argv[1]; sys.path.insert(0, S + '/r5/code'); sys.path.insert(0, '<ROUND4>/research'); import torch, numpy as np; torch.cuda.set_per_process_memory_fraction(.25); import aug9, os
class Fake:
    ps = 16
    def __call__(s, x): return x
part = sys.argv[2]; real = os.path.exists(f'<LIGH_BIG>/data/r4/k400/{part}_img512.npy'); A, B = aug9.Aug8(S, [part], bb=Fake()), aug9.Aug8(S, [part], bb=Fake(), sharp=True); print(part, 'real 512-pixel frames' if real else 'enlarged frames', len(A.mov), tuple(B.img.shape)); lap = lambda x: float((x[..., 1:-1, 1:-1] * 4 - x[..., :-2, 1:-1] - x[..., 2:, 1:-1] - x[..., 1:-1, :-2] - x[..., 1:-1, 2:]).abs().mean())
for det in (0, 1):
    A.detail = B.detail = det; o = []
    for D in (A, B): torch.manual_seed(3); np.random.seed(3); torch.cuda.manual_seed(3); o.append(D.batch(8, .5, 2.5, .5))
    print('stage 1, detail', det, '| picture difference', round(float((o[0][5] - o[1][5]).abs().mean()) * 255, 2), 'grey levels | labels equal', all(bool(torch.equal(x, y)) for x, y in zip(o[0][1:5], o[1][1:5])), '| sharpness 256 / 512:', round(lap(o[0][5]) * 255, 2), round(lap(o[1][5]) * 255, 2))
o = []
for D in (A, B): torch.manual_seed(4); np.random.seed(4); torch.cuda.manual_seed(4); o.append(D.batch8(6, 4))
for x, y in zip(o[0][0], o[1][0]): print('zoom', x['zoom'], '| picture difference', round(float((x['img'] - y['img']).abs().mean()) * 255, 2), '| labels equal', all(bool(torch.equal(x[k], y[k])) for k in ('pk', 'wm', 'w', 'llr', 'tot', 'edge')), '| sharpness', round(lap(x['img']) * 255, 2), round(lap(y['img']) * 255, 2))
