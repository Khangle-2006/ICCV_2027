"""How good is the teacher? On the dev videos of DAVIS (annotated), the region that our motion labels would give for a poke is compared with the annotated instance and with
the whole annotated group. Same frames, same time offsets, same square crop of 256 pixels, same flow network and same likelihood ratio as in training.   usage: teacher9.py S"""
import sys, os, time; S = sys.argv[1]; sys.path[:0] = [S + '/r5/code', '<ROUND4>/research']; os.environ.setdefault('KK_ROOT', S + '/r3work'); import numpy as np, cv2, torch, torch.nn.functional as F, looks, gh; torch.cuda.set_per_process_memory_fraction(.25); torch.set_grad_enabled(False); dev = 'cuda'; HOR = (-16, -8, 8, 16); ROOT = '<LIGH_BIG>/data'
sys.path.insert(0, S + '/r3_src/kinematic_spring_kernel_round3/code'); import ev; D = ev.davis_load('train'); keys = []
for v, (f, lab, cov) in D.items():
    for t in range(0, len(f), 8):
        L, C = lab[t].reshape(-1), cov[t].reshape(-1)
        if any((L == k).sum() >= 6 and ((L == k) & (C >= .7)).any() for k in np.unique(L) if k): keys.append((v, t))
imgs, im, cen, masks, grp, _ = looks.base(S, 'davis_train'); assert len(keys) == len(imgs); J = S + '/r3work/data/DAVIS/JPEGImages/480p'; n = len(im); OUT = f'{ROOT}/r4/k400/d0'; os.makedirs(os.path.dirname(OUT), exist_ok=True)


def crop(j, v, fr):
    f = sorted(os.listdir(f'{J}/{v}'))
    if not 0 <= fr < len(f): return None
    a = cv2.cvtColor(cv2.imread(f'{J}/{v}/{f[fr]}'), cv2.COLOR_BGR2RGB); h, w = a.shape[:2]; s = min(h, w); x = int(np.clip(round(cen[j, 0] * w - s / 2), 0, w - s)); y = int(np.clip(round(cen[j, 1] * h - s / 2), 0, h - s)); return a[y:y + s, x:x + s], (x, y, s)


if not os.path.exists(OUT + '_meta.npz'):
    from torchvision.models.optical_flow import raft_small; net = raft_small(weights=None); net.load_state_dict(torch.load(S + '/torch_home/hub/checkpoints/raft_small_C_T_V2-01064c6d.pth', map_location='cpu')); net = net.to(dev).eval(); I = np.zeros((n, 256, 256, 3), np.uint8); FL = np.zeros((n, 4, 64, 64, 4), np.float16); ok = np.zeros(n, bool); M = np.zeros((n, 2, 32, 32), np.float32); PK = np.zeros(n, int); yy, xx = torch.meshgrid(torch.arange(448., device=dev), torch.arange(448., device=dev), indexing='ij'); t0 = time.time()
    def warp(f, g): return F.grid_sample(f, torch.stack([(xx + g[:, 0]) / 447 * 2 - 1, (yy + g[:, 1]) / 447 * 2 - 1], -1), align_corners=True, padding_mode='border')
    for j in range(n):
        v, t = keys[im[j]]; fn = sorted(os.listdir(f'{J}/{v}')); t = fn.index(os.path.splitext(str(np.load(f'{ev.FE}/{v}.npz')['frames'][t]))[0] + '.jpg'); fr = [crop(j, v, t + h) for h in (0,) + HOR]
        if fr[0] is None: continue
        x, y, s = fr[0][1]; small = [None if a is None else cv2.resize(a[0], (256, 256), interpolation=cv2.INTER_AREA) for a in fr]; good = [a is not None for a in small[1:]]
        if not any(good): continue
        I[j] = small[0]; m = masks(j); M[j] = [cv2.resize(q[y:y + s, x:x + s].astype(np.float32), (32, 32), interpolation=cv2.INTER_AREA) for q in m]; h, w = m[0].shape; PK[j] = int(np.clip((cen[j, 1] * h - y) / s * 32, 0, 31)) * 32 + int(np.clip((cen[j, 0] * w - x) / s * 32, 0, 31))
        z = F.interpolate(torch.from_numpy(np.stack([a if a is not None else small[0] for a in small])).to(dev).permute(0, 3, 1, 2).float() / 255, (448, 448), mode='bicubic', align_corners=False).clamp(0, 1) * 2 - 1; a, c = z[:1].expand(4, -1, -1, -1), z[1:]; fw, bw = net(a, c, num_flow_updates=12)[-1], net(c, a, num_flow_updates=12)[-1]; bb = warp(bw, fw); tx, ty = xx + fw[:, 0], yy + fw[:, 1]; con = ((fw + bb).pow(2).sum(1) < .01 * (fw.pow(2).sum(1) + bb.pow(2).sum(1)) + 1.) & (tx >= 0) & (tx <= 447) & (ty >= 0) & (ty <= 447); con &= torch.tensor(good, device=dev)[:, None, None]
        f14 = fw / 14; mm = F.avg_pool2d(f14, 7); vv = (F.avg_pool2d(f14 ** 2, 7) - mm ** 2).clamp_min(0).mean(1, keepdim=True); o = F.avg_pool2d(con.float()[:, None], 7); FL[j] = torch.cat([mm, vv, o], 1).permute(0, 2, 3, 1).clamp(-60, 60).half().cpu().numpy(); ok[j] = True
    np.save(OUT + '_img.npy', I); np.save(OUT + '_flow.npy', FL); np.savez(OUT + '_gt.npz', M=M, pk=PK); np.savez(OUT + '_meta.npz', ok=ok, clip=np.arange(n)); print('flow', int(ok.sum()), f'{time.time() - t0:.0f}s', flush=True)
import aug9
from aug4 import cells
C = cells(ROOT, 'd0'); z = np.load(OUT + '_gt.npz'); ix = C['ok']
class NoBB: ps = 14
A = aug9.Aug.__new__(aug9.Aug); A.bb = None; A.ps = 14; A.dev = dev; A.y, A.v, A.pw = C['y'], C['v'], C['pw']; A.img = torch.from_numpy(np.load(OUT + '_img.npy')[ix]); A.src = torch.arange(len(ix)); R = []
for a in range(0, len(ix), 64):
    i = torch.arange(a, min(a + 64, len(ix))); g = torch.Generator(device=dev).manual_seed(0); _, m, V, pw = A.window(i, 32, torch.ones(len(i), device=dev), g); b = len(i); H = m.shape[1]; y = m.permute(0, 1, 3, 4, 2).reshape(b, H, 1024, 2); V = V.reshape(b, H, 1024); pk = torch.from_numpy(z['pk'][ix[a:a + 64]]).to(dev)[:, None]; llr, on = gh.evidence(y, V, pk); llr = gh.connect(llr, pk, 32, 32)[:, 0]; G = torch.from_numpy(z['M'][ix[a:a + 64]]).to(dev).reshape(b, 2, 1024); sure = (torch.sigmoid(llr) * 2 - 1).abs(); P = (llr > 0).float()
    for w in (torch.ones_like(sure), sure): i_ = torch.einsum('bn,bkn,bn->bk', P, G, w); R.append(torch.cat([i_ / ((P * w).sum(-1)[:, None] + torch.einsum('bkn,bn->bk', G, w) - i_).clamp_min(1e-6), on.float().reshape(b, 1), (pw.reshape(b, -1).gather(1, pk) > 0).float()], 1).cpu())
plain, conf = torch.cat(R[0::2]), torch.cat(R[1::2]); use = plain[:, 3] > 0; print('pokes', n, 'with flow', len(ix), 'poked token moves', int(use.sum()))
for nm, r in (('all tokens', plain), ('weighted by confidence', conf)): r = r[use]; print(f'{nm:24s} IoU with the instance {100 * r[:, 0].mean():.1f}, with the group {100 * r[:, 1].mean():.1f}, with the better of the two {100 * r[:, :2].amax(1).mean():.1f}')
