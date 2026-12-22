"""Is the value an expected IoU?  (1) motion clips that were never trained on: predicted value against the soft IoU with the region that moved, all looks taken, plain and under the weight w(T) of the training loss;
(2) a correction with two numbers (scale and shift of the logit), fitted on half of these clips: it changes no decision; (3) the annotated dev sets.
usage: calib9.py S READER STAGE2[,STAGE2..] DEVFILE [N images]      (all second stages are read on the same pokes; one file calib_STAGE2.json each)"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import HERE, ROOT, BIG
import sys, os, json; S, rd, s2, df = sys.argv[1:5]; N = int(sys.argv[5]) if len(sys.argv) > 5 else 600; sys.path.insert(0, HERE); _a = sys.argv; sys.argv = [_a[0], S, 'x', '0', 'x']; import numpy as np, torch, stage9, aug9, reader9; sys.argv = _a; from engine9 import load_across; dev = 'cuda'
OUT = stage9.OUT; R = reader9.Read(S, rd); keep = aug9.Aug.__init__
def held(s, *a, **k): k['held'] = True; keep(s, *a, **k)
aug9.Aug.__init__ = held; D = stage9.train_readings(R, 77, N, parts=os.environ.get('PARTS', 'p0,p1,p2,p3,p4,p5')); aug9.Aug.__init__ = keep


@torch.no_grad()
def values(net, d, ks, zoom): n = len(d['q']); return torch.cat([net({k: d[k][a:a + 128].to(dev).float() for k in ('z', 'q', 'w')}, torch.ones(min(128, n - a), len(zoom), dtype=torch.bool, device=dev), ks.to(dev), zoom.to(dev).float()) for a in range(0, n, 128)]).reshape(n, -1).cpu()


def rel(p, t, bins=10):
    """reliability: mean prediction and mean truth per tenth of the predictions; expected calibration error"""
    k = np.clip((p * bins).astype(int), 0, bins - 1); c = [(round(float(p[k == b].mean()), 3), round(float(t[k == b].mean()), 3), int((k == b).sum())) for b in range(bins) if (k == b).sum() > 30]; return c, float(sum(abs(a - b) * n for a, b, n in c) / sum(n for *_, n in c))


E = torch.load(f'{OUT}/{df}.pt', map_location='cpu', weights_only=False); I = D['iou'].float().cpu().reshape(len(D['q']), -1); lv = D['live'].cpu().reshape(len(I), -1); half = torch.arange(len(I)) % 2 == 0; W = (D['iou'].amax((1, 2)).float() ** 2 * stage9.balance(D)).cpu().numpy()      # W: the weight of a poke in the second stage of training
def row(out, nm, q_, I_, fix, lv_=None, w_=None, second=None):
    g = np.arange(len(q_)); j = q_.argmax(1).numpy(); t = I_.numpy()[g, j]; r = {}
    for w, f in (('raw', lambda x: torch.sigmoid(x).numpy()), ('corrected', fix)):
        k = np.ones(len(g), bool) if w == 'raw' or second is None else second; p = f(q_); m = np.ones_like(p, bool) if lv_ is None else lv_.numpy(); m = m & k[:, None]; c, e = rel(p[m], I_.numpy()[m]); pc, tc = p[g, j][k], t[k]; r[w] = dict(chosen_predicted=round(float(pc.mean()), 4), chosen_true=round(float(tc.mean()), 4), best=round(float(I_.numpy().max(1)[k].mean()), 4), ece_all_stops=round(e, 4), ece_chosen=round(rel(pc, tc)[1], 4), corr_chosen=round(float(np.corrcoef(pc, tc)[0, 1]), 3), curve=c, curve_chosen=rel(pc, tc)[0])
        if w_ is not None: r[w].update(weighted_predicted=round(float((pc * w_[k]).sum() / w_[k].sum()), 4), weighted_true=round(float((tc * w_[k]).sum() / w_[k].sum()), 4))
    out[nm] = r; print(nm, len(q_), {w: {k: v for k, v in d.items() if 'curve' not in k} for w, d in r.items()}, flush=True)
for s in s2.split(','):
    net = load_across(S, f'{OUT}/{s}.pt'); q = values(net, D, D['ks'], D['zoom']); par = torch.tensor([1., 0.], requires_grad=True); opt = torch.optim.LBFGS([par], max_iter=60)
    def closure(): opt.zero_grad(); l = torch.nn.functional.binary_cross_entropy_with_logits(q[half][lv[half]] * par[0] + par[1], I[half][lv[half]].clamp(0, 1)); l.backward(); return l
    opt.step(closure); a, b = (float(v) for v in par.detach()); out = dict(scale=a, shift=b); fix = lambda x: torch.sigmoid(x * a + b).numpy(); print('==', s, 'scale', round(a, 3), 'shift', round(b, 3)); row(out, 'held-out motion clips', q, I, fix, lv, W, ~half.numpy())
    for st, d in E.items(): row(out, st, values(net, d, d['ks'], d['zoom']), d['iou'][:, :, 0].reshape(len(d['q']), -1).float(), fix)
    json.dump(out, open(f'{OUT}/calib_{s}.json', 'w'))
