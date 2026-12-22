"""Picture pieces of the architecture figure.   (1) label strip from the DAVIS dev clips: frame, flow, evidence   usage: fig_parts.py S look | fig_parts.py S strip j"""
import sys, os; S, what = sys.argv[1:3]; sys.path[:0] = [S + '/r5/code', '<ROUND4>/research']; os.environ.setdefault('KK_ROOT', S + '/r3work'); import numpy as np, cv2, torch, gh, aug9; from aug4 import cells; ROOT = '<LIGH_BIG>/data'; O = ROOT + '/r4/k400/d0'; P = S + '/r5/figs/parts/'; torch.set_num_threads(4)
C = cells(ROOT, 'd0'); z = np.load(O + '_gt.npz'); ix = C['ok']; ix = np.asarray(ix); ix = np.flatnonzero(ix) if ix.dtype == bool else ix; pos = {int(q): i for i, q in enumerate(ix)}; A = aug9.Aug.__new__(aug9.Aug); A.bb = None; A.ps = 14; A.dev = 'cpu'; A.y, A.v, A.pw = C['y'], C['v'], C['pw']; A.img = torch.from_numpy(np.load(O + '_img.npy')[ix]); A.src = torch.arange(len(ix))


def label(i, pk=None):
    g = torch.Generator().manual_seed(0); _, m, V, pw = A.window(torch.tensor([i]), 32, torch.ones(1), g); H = m.shape[1]; y = m.permute(0, 1, 3, 4, 2).reshape(1, H, 1024, 2); V = V.reshape(1, H, 1024); pk = int(z['pk'][ix[i]]) if pk is None else pk; l, on = gh.evidence(y, V, torch.tensor([[pk]])); l = gh.connect(l, torch.tensor([[pk]]), 32, 32)[0, 0]; return y[0], V[0], pw.reshape(-1), l.reshape(32, 32).numpy(), pk, bool(on.reshape(-1)[0])
def wheel(f, top):
    a = np.arctan2(f[..., 1], f[..., 0]); r = np.clip(np.hypot(f[..., 0], f[..., 1]) / top, 0, 1); h = np.stack([((a / np.pi + 1) * 90).astype(np.uint8), (r * 230).astype(np.uint8), np.full(a.shape, 255, np.uint8)], -1); return cv2.cvtColor(h, cv2.COLOR_HSV2RGB)
up = lambda a, n=384: cv2.resize(a, (n, n), interpolation=cv2.INTER_NEAREST)
def evid(I, l, pk, n=384):
    I = cv2.resize(I, (n, n), interpolation=cv2.INTER_CUBIC).astype(float); g = I.mean(2, keepdims=True).repeat(3, 2) * .5 + 127; p = up((1 / (1 + np.exp(-l))).astype(np.float32), n)[..., None]; c = np.array([37, 125, 224.]) * p + np.array([255, 255, 255.]) * (1 - p); k = up(np.abs(1 / (1 + np.exp(-l)) * 2 - 1).astype(np.float32), n)[..., None] * .62; return (g * (1 - k) + c * k).clip(0, 255).astype(np.uint8)
def dot(a, pk, n=384): y, x = (pk // 32 + .5) * n / 32, (pk % 32 + .5) * n / 32; a = a.copy(); cv2.circle(a, (int(x), int(y)), 13, (255, 255, 255), -1, cv2.LINE_AA); cv2.circle(a, (int(x), int(y)), 9, (244, 114, 48), -1, cv2.LINE_AA); return a


if what == 'look':
    J = [int(v) for v in sys.argv[3].split(',')]; rows = []
    for j in J:
        if j not in pos: print(j, 'no flow'); continue
        i = pos[j]; y, V, pw, l, pk, on = label(i); q = torch.sigmoid(torch.from_numpy(l)).numpy(); I = A.img[i].numpy(); top = np.quantile(y.norm(dim=-1).numpy(), .98) + 1e-3; rows.append(np.concatenate([dot(up(I), pk), *[up(wheel(y[h].reshape(32, 32, 2).numpy(), top)) for h in (1, 2)], dot(evid(I, l, pk), pk)], 1)); print(j, 'moves', on, 'tokens with it', int((l > 0).sum()))
    cv2.imwrite(S + '/r5/figs/strip_look.png', cv2.resize(np.concatenate(rows)[..., ::-1], None, fx=.4, fy=.4, interpolation=cv2.INTER_AREA))
else:
    j = int(sys.argv[3]); i = pos[j]; y, V, pw, l, pk, on = label(i); I = A.img[i].numpy(); top = np.quantile(y.norm(dim=-1).numpy(), .98) + 1e-3; w = lambda n, a: cv2.imwrite(P + n, a[..., ::-1])
    w('s_img.png', dot(cv2.resize(I, (384, 384), interpolation=cv2.INTER_CUBIC), pk)); [w(f's_flow{h}.png', up(wheel(y[h].reshape(32, 32, 2).numpy(), top))) for h in range(4)]; w('s_evid.png', dot(evid(I, l, pk), pk)); print('ok', on, int((l > 0).sum()))
