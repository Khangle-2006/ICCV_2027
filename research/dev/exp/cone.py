"""Are true IoU curves along the chain close to Lam p with p >= 0 (a belief over stops)? Fit error for true curves of drawn masks, against shuffled curves of the same kind (control)."""
import sys; S = sys.argv[1]; import torch, numpy as np; torch.set_num_threads(8); OUT = '<LIGH_BIG>/out'; E = torch.load(f'{OUT}/dev_mid2_s0.pt', map_location='cpu', weights_only=False)
def fit(q, ks, it=600):
    k = ks.float(); L = torch.minimum(k[:, None], k[None]) / torch.maximum(k[:, None], k[None]); p = torch.full_like(q, 1 / q.shape[-1]); n = L.sum(0)
    for _ in range(it): p = p * ((q / (p @ L).clamp_min(1e-9)) @ L) / n
    return p, p @ L
for st, d in E.items():
    for l in (0, 2):
        q = d['iou'][:, l, 0].float().clamp(0, 1); ks = d['ks'][l]; p, f = fit(q, ks); e = (f - q).abs(); r = p / p.sum(1, keepdim=True).clamp_min(1e-9); ent = torch.exp(-(r * r.clamp_min(1e-9).log()).sum(1)); g = torch.arange(len(q)); t = q[g, f.argmax(1)]; c = q[:, torch.randperm(q.shape[1])]; pc, fc = fit(c, ks)
        print(f'{st:12s} zoom {float(d["zoom"][l])}: mean |fit - curve| {float(e.mean()):.3f}, largest along a curve (median) {float(e.amax(1).median()):.3f} | stop chosen from the fit reaches {100 * float(t.mean()):.1f} of {100 * float(q.amax(1).mean()):.1f} | mass {float(p.sum(1).mean()):.2f}, effective number of stops {float(ent.median()):.1f} | shuffled curve: error {float((fc - c).abs().mean()):.3f}')
