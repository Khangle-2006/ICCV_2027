"""The rival with our training signal and without our method: the score head of a promptable segmenter, fitted again to labels of motion, chooses among its three masks.
Input: sam_tokens.py on the frames that our own model is trained on (four pokes per frame; target: IoU of every mask with what moved, undecided pixels left out).
 rule    least squares on the number of the mask, log area, log predicted IoU and their squares and products
 head    the model's own score head (three layers, started from the official weights), all else frozen
 wide    a network on everything the decoder says about a mask: input of the score head, token of that mask, predicted IoU and area -> its IoU; from scratch
Every kind is trained with equal weights (w0) and with weights that even out the size of what moved (w1, as our second step does), with three lengths; which one is used, and the exponents a, g of  score * Q^a * A^g , are decided on the
three development sets with drawn masks, as for our own rules.
usage: sam_refit.py S MODEL DIR OUT.npz [seeds]        MODEL sam_b | sam21_l      -> prints the development scores; OUT holds the scores of all development and test pokes that have tokens, three seeds"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import HERE, ROOT, BIG
import sys, os, glob, json, numpy as np, torch, torch.nn as nn, torch.nn.functional as F; S, model, DIR, out = sys.argv[1:5]; NS = int(sys.argv[5]) if len(sys.argv) > 5 else 3; torch.set_num_threads(int(os.environ.get('THREADS', 4))); D = BIG; DEV = ('spelke_dev', 'coco_dev', 'davis_train')


def npz(st):
    L = [np.load(f, allow_pickle=True) for f in sorted(glob.glob(f'{DIR}/tok_{st}_{model}_p*.npz'))]
    if not L: return None
    r = {k: np.concatenate([f[k] for f in L]) for k in L[0].files}; o = r['idx'].argsort(); return {k: v[o] for k, v in r.items()}


class Head(nn.Module):
    """the official score head: three linear layers of width 256; SAM 2 ends with a sigmoid"""
    def __init__(s, w, sig): super().__init__(); s.l = nn.ModuleList([nn.Linear(v.shape[1], v.shape[0]) for k, v in w if k.endswith('weight')]); s.sig = sig; [getattr(s.l[i // 2], ('weight', 'bias')[i % 2]).data.copy_(v.float()) for i, (k, v) in enumerate(w)]
    def forward(s, x, *_):
        for i, l in enumerate(s.l): x = l(x) if i + 1 == len(s.l) else F.relu(l(x))
        return (torch.sigmoid(x) if s.sig else x)[:, 1:4]


class Wide(nn.Module):
    def __init__(s, d=256): super().__init__(); s.n = nn.Sequential(nn.Linear(512 + 5, d), nn.GELU(), nn.Dropout(.1), nn.Linear(d, d), nn.GELU(), nn.Dropout(.1), nn.Linear(d, 1)); s.e = nn.Parameter(torch.zeros(3, 256))
    def forward(s, I, H, Q, A): b = len(I); z = torch.cat([F.layer_norm(I, (256,))[:, None].expand(b, 3, 256), F.layer_norm(H, (256,)) + s.e[None], Q[..., None], A.clamp_min(1e-5).log()[..., None] / 5, torch.eye(3)[None].expand(b, 3, 3)], -1); return torch.sigmoid(s.n(z)[..., 0])


def feats(x):
    """rule: the number of the mask (one column each), log area and log confidence, squares and product, all per mask number"""
    a, q = np.log(x['A'].astype(float).clip(1e-5)) / 5, np.log(x['Q'].astype(float).clip(1e-4, 1)); f = np.stack([np.ones_like(a), a, q, a * a, q * q, a * q], -1); n = len(a); o = np.zeros((n, 3, 18)); [o.__setitem__((slice(None), k, slice(6 * k, 6 * k + 6)), f[:, k]) for k in range(3)]; return o


T = npz('motion_fit'); X = {st: npz(st) for st in DEV}; assert T is not None and all(v is not None for v in X.values()), 'tokens are missing'; t = {k: torch.from_numpy(T[k].astype(np.float32)) for k in 'IHQAU'}; n = len(T['idx']); print(model, n, 'training pokes on', len(np.unique(T['im'])), 'frames; own choice', round(100 * float(T['U'][np.arange(n), T['Q'].argmax(1)].mean()), 1), 'best', round(100 * float(T['U'].max(1).mean()), 1))
size = np.load(f'{DIR}/size_motion_fit.npy') if os.path.exists(f'{DIR}/size_motion_fit.npy') else (T['A'] * T['U']).max(1); b = np.digitize(np.log(size.clip(1e-4)), np.linspace(np.log(1e-3), 0, 9)); w1 = (1 / np.bincount(b, minlength=11)[b]); w1 = np.minimum(w1 / w1.mean(), 5.); W = dict(w0=torch.ones(n), w1=torch.from_numpy((w1 / w1.mean()).astype(np.float32)))
if model == 'sam_b': sd = torch.load(D + '/weights/sam_vit_b_01ec64.pth', map_location='cpu', weights_only=True); pre = 'mask_decoder.iou_prediction_head.'
else: sd = torch.load(D + '/dl/sam21/sam2.1_hiera_large.pt', map_location='cpu', weights_only=True); sd = sd.get('model', sd); pre = 'sam_mask_decoder.iou_prediction_head.'
w_ = [(k, v) for k, v in sd.items() if k.startswith(pre)]; same = Head(w_, model != 'sam_b')(t['I'][:200]); print('the head is read correctly: largest difference from the stored scores', round(float((same - t['Q'][:200]).abs().max()), 4))


def pick(x, sc): return 100 * float(x['U'][np.arange(len(sc)), sc.argmax(1)].mean())
def run(f, x): return f(*(torch.from_numpy(x[k].astype(np.float32)) for k in 'IHQA')).detach().numpy()


C, EP = {}, dict(head=(2, 6, 20), wide=(4, 10, 25))
for wn, w in W.items():
    Z = feats(T).reshape(-1, 18); g = np.repeat(w.numpy(), 3); B = np.linalg.solve((Z * g[:, None]).T @ Z + 1e-3 * np.eye(18) * len(Z) / 18, (Z * g[:, None]).T @ T['U'].astype(float).reshape(-1)); C[f'rule {wn}'] = [lambda x, B=B: feats(x) @ B] * NS
for kind in ('head', 'wide'):
    for wn, w in W.items():
        keep = {e: [] for e in EP[kind]}
        for s in range(NS):
            torch.manual_seed(s); net = Head(w_, model != 'sam_b') if kind == 'head' else Wide(); opt = torch.optim.AdamW(net.parameters(), lr=1e-4 if kind == 'head' else 5e-4, weight_decay=1e-2 if kind == 'head' else .05); E = max(EP[kind]); r = torch.Generator().manual_seed(s); bs = 256; net.train()
            for e in range(E):
                for i in torch.randperm(n, generator=r).split(bs): q = net(t['I'][i], t['H'][i], t['Q'][i], t['A'][i]); loss = (w[i, None] * ((q - t['U'][i]) ** 2 if kind == 'head' else F.binary_cross_entropy(q.clamp(1e-5, 1 - 1e-5), t['U'][i], reduction='none'))).mean(); opt.zero_grad(); loss.backward(); opt.step()
                if e + 1 in keep: import copy; m = copy.deepcopy(net).eval(); keep[e + 1].append(m)
        for e, ms in keep.items(): C[f'{kind} {wn} {e}'] = [lambda x, m=m: run(m, x) for m in ms]
R = {}; own = {st: pick(x, x['Q']) for st, x in X.items()}; print('development sets (spelke coco davis | mean): own confidence', ' '.join(f'{v:.1f}' for v in own.values()), '|', f'{np.mean(list(own.values())):.1f}')
for k, fs in C.items(): R[k] = {st: float(np.mean([pick(x, f(x)) for f in fs])) for st, x in X.items()}; print(f'  {k:14s}', ' '.join(f'{v:.1f}' for v in R[k].values()), '|', f'{np.mean(list(R[k].values())):.1f}')
best = {kind: max((k for k in R if k.startswith(kind)), key=lambda k: np.mean(list(R[k].values()))) for kind in ('rule', 'head', 'wide')}; print('chosen on the development sets:', best)
J = dict(model=model, n=n, own=own, dev=R, best=best); O = {}
for f in sorted(glob.glob(f'{DIR}/tok_*_{model}_p0.npz')):
    st = os.path.basename(f)[4:-len(f'_{model}_p0.npz')]
    if st == 'motion_fit': continue
    x = npz(st); O[f'{st}/idx'] = x['idx']; O[f'{st}/Q'] = x['Q']; O[f'{st}/A'] = x['A']; O[f'{st}/U'] = x['U']
    for kind, k in best.items(): O[f'{st}/{kind}'] = np.stack([g(x) for g in C[k]]).astype(np.float32)
np.savez_compressed(out, **O); json.dump(J, open(out[:-4] + '.json', 'w'), indent=1); print('kept:', sorted({k.split('/')[0] for k in O}))
