"""SAM's masks, our stop. SAM ViT-B (official weights) proposes three masks for the click; which of them is the answer, and in which order the others follow, is decided by the expected IoU that LIGH's belief (learned from video) gives to each:
V(A) = sum over looks l and stops k of p_lk IoU(A, region k of look l) / sum p. The masks stay exactly as SAM made them. Further clicks go to SAM alone, as in its official use, with the chosen mask as the last mask.
Everything else (images, pokes, click simulator, measures) is that of sam_one.py, through the same scoring scripts.
usage: sam_lig.py S SET [part nparts]          SET as in sam_one.py
env PICK=belief (READER, STAGE2: the two weight files) | largest | middle | smallest | own (SAM's choice, for a check) | growth (READER@THRESHOLD, untrained growth: IoU with its answer) | dec (READER = checkpoint of the mask decoder: IoU with its answer)"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import HERE, ROOT, BIG
import sys, os, runpy; S, st = sys.argv[1:3]; part, np_ = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (0, 1); HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); os.environ.setdefault('KK_ROOT', S + '/r3work'); PICK, READER, STAGE2 = os.environ.get('PICK', 'belief'), os.environ.get('READER'), os.environ.get('STAGE2')
os.environ['SAM_FIRST'] = 'max'; import numpy as np, torch, engine9 as e9; LIGH = e9.Model; _argv = sys.argv; sys.argv = [_argv[0], S, st]; import sam_one; K = 56; dev = 'cuda'
if PICK == 'growth': _run, runpy.run_path, sys.argv = runpy.run_path, lambda *a, **k: None, [_argv[0], S, READER.split('@')[0], 'spelke_dev', READER.split('@')[1]]; import rule_one; runpy.run_path = _run; LIGH = e9.Model                # rule_one puts its model into engine9 and starts a scoring script, which is not wanted here
if PICK == 'dec': sys.argv = [_argv[0], S, READER, 'spelke_dev']; import dec_one


@torch.no_grad()
def on_tokens(A, size, win, th, tw, ps):
    """share of every token of a look that the mask covers (A: n x 256 x 256 logits of SAM; win: y, x, H, W of the look in the image), and the area of the whole mask in tokens of this look"""
    h, w = size[0] / 4, size[1] / 4; r = torch.arange(256, device=A.device) + .5; B = (A > 0).double() * (r < h)[:, None] * (r < w); J = torch.nn.functional.pad(B.cumsum(1).cumsum(2), (1, 0, 1, 0)); y, x, H, W = (float(v) for v in win[:4]); ry, rx = ((torch.arange(th + 1, device=A.device, dtype=torch.double) * ps + y) / H * h).clamp(0, 256), ((torch.arange(tw + 1, device=A.device, dtype=torch.double) * ps + x) / W * w).clamp(0, 256)
    def at(J, r, d): i = r.floor().long().clamp(max=255); f = (r - i).reshape([-1 if k == d else 1 for k in range(3)]); return J.index_select(d, i) * (1 - f) + J.index_select(d, i + 1) * f
    k = at(at(J, ry, 1), rx, 2); s = k[:, 1:, 1:] - k[:, :-1, 1:] - k[:, 1:, :-1] + k[:, :-1, :-1]; unit = (h / H * ps) * (w / W * ps); return (s / unit).clamp(0, 1).reshape(len(A), -1).float(), (B.sum((1, 2)) / unit).float()


class SamLig(sam_one.SamModel):
    def __init__(s): super().__init__(); s.m = None if PICK in ('largest', 'middle', 'smallest', 'own') else dec_one.DecModel(S, READER) if PICK == 'dec' else LIGH(S, READER.split('@')[0], *([STAGE2] if PICK == 'belief' else []))

    @torch.no_grad()
    def start(s, images, im, clicks):
        st = super().start(images, im, clicks)
        if s.m is None: return st
        g = s.m.start(images, im, clicks)
        if PICK == 'belief':
            rd = s.m.read(g); v, ks, _ = s.m.values(g, rd); p, _ = e9.belief(torch.where(v > -1e3, torch.sigmoid(v.float()), torch.zeros_like(v)), ks)
            for b, o in enumerate(st['O']): o['chain'] = [(L['w'][b].tolist(), L['th'], L['tw'], r['shell'][b].long().reshape(-1), (p[b, l] / p[b].sum().clamp_min(1e-9)).float()) for l, (L, r) in enumerate(zip(g['L'], rd))]
        else:
            T = s.m.answer(g, images[im[0]].shape[:2])[0]; [o.__setitem__('T', T[b]) for b, o in enumerate(st['O'])]                # all images of a batch have one size
        return st

    @torch.no_grad()
    def V(s, o, lo, q):
        """expected IoU of every mask"""
        e, size, sh = o['e']
        if PICK == 'own': return q
        if PICK in ('largest', 'middle', 'smallest'):
            r = torch.arange(256, device=lo.device) + .5; a = ((lo > 0).double() * (r < size[0] / 4)[:, None] * (r < size[1] / 4)).sum((1, 2)); i = a.argsort(); w = torch.zeros(len(lo), device=lo.device); w[i] = dict(largest=torch.tensor([.1, .2, .3]), smallest=torch.tensor([.3, .2, .1]), middle=torch.tensor([.1, .3, .2]))[PICK].to(lo.device); return w
        if PICK == 'belief':
            V = torch.zeros(len(lo), device=lo.device)
            for w, th, tw, sh_, p in o['chain']: x, area = on_tokens(lo, size, w, th, tw, s.m.ps); k = sh_.clamp(0, K); c = torch.zeros(len(lo), K + 1, device=lo.device).index_add_(1, k, x)[:, :K].cumsum(1); n = torch.zeros(K + 1, device=lo.device).index_add_(0, k, torch.ones_like(x[0]))[:K].cumsum(0); V += (c / (n[None] + area[:, None] - c).clamp_min(1e-6) * p).sum(1)
            return V
        X = s.net.postprocess_masks(lo[None], size, o['T'].shape)[0] > 0; T = o['T'] > 0; return ((X & T).sum((1, 2)) / (X | T).sum((1, 2)).clamp_min(1)).float()

    @torch.no_grad()
    def run(s, o):
        if o['out'] is None and len(o['c']) == 1: lo, q = super().run(o); v = s.V(o, lo, q); i = v.argsort(descending=True, stable=True); o['out'] = lo[i], v[i]; o['low'] = lo[i[0]]
        return super().run(o)


if __name__ == '__main__':
    e9.Model = lambda *a, **k: SamLig(); os.environ.setdefault('TAG', 'sam_' + PICK)
    if st == 'spelke_off': sys.argv = [HERE + '/official.py', S, 'sam', 'none', os.environ.get('WHICH', 'dev'), str(part), str(np_)]
    elif st.startswith('click:'): sys.argv = [HERE + '/noc.py', S, 'sam', 'none', st[6:], os.environ.get('NC', '20'), os.environ.get('MAX', str(10 ** 9)), str(part), str(np_)]
    else: sys.argv = [HERE + '/score9.py', S, 'sam', 'none', st, str(part), str(np_)]
    runpy.run_path(sys.argv[0], run_name='__main__')
