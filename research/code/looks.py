"""Looks: the same poke seen at several zooms with a fixed budget of at most 32 x 32 tokens (zoom = tokens per base token; < 1 shows the
whole image with fewer tokens, > 1 shows a window around the poke). Frozen tokens, the response of the untrained springs and the exact
coverage of every token by the target masks are cached, so a checkpoint is scored on all looks in seconds.
usage: looks.py S SET ZOOMS [max_pokes]  -> r4/looks/SET_zZ.npz"""
import sys, os, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cv2; cv2.setNumThreads(2)


def base(S, st):
    """images, image index per poke, poke position (fractions), target masks (uint8 H,W per poke), extra target, group, base grid"""
    if st.startswith(('spelke', 'coco')):
        z = np.load(f'{S}/r4/out/{st}.npz'); p = np.load(f'{S}/r4/out/pix_{st}.npz'); g = z['ix'] >= 0; n = int(g.sum()); im, tk = np.zeros(n, int), np.zeros(n, int); im[z['ix'][g]] = np.nonzero(g)[0]; tk[z['ix'][g]] = z['poke'][g]; imgs = p['imgs']; bits = p['bits']
        return imgs, im, np.stack([(tk % 32 + .5) / 32, (tk // 32 + .5) / 32], 1), (lambda j: [np.unpackbits(bits[j]).reshape(448, 448)]), z['group'], (32, 32)
    import ev; from scipy import ndimage; sp = st.split('_')[1]; D = ev.davis_load(sp); seed, every, per = (1, 8, 2) if sp == 'train' else (2, 5, 3); rec = []; calls = []
    def fn(u, gh, gw, pk): calls.append(list(pk)); return np.zeros((len(pk), 576), np.float32)
    rec = ev.davis_records(fn, D, seed, every, per); keys = []
    for v, (f, lab, cov) in D.items():
        for t in range(0, len(f), every):
            L, C = lab[t].reshape(-1), cov[t].reshape(-1)
            if any((L == k).sum() >= 6 and ((L == k) & (C >= .7)).any() for k in np.unique(L) if k): keys.append((v, t))
    assert len(keys) == len(calls); imgs, ann, im, tk, inst = [], [], [], [], []; j = 0
    for i, ((v, t), c) in enumerate(zip(keys, calls)):
        fr = str(np.load(f'{ev.FE}/{v}.npz')['frames'][t]); fr = os.path.splitext(fr)[0]; imgs.append(cv2.cvtColor(cv2.imread(f'{S}/r3work/data/DAVIS/JPEGImages/480p/{v}/{fr}.jpg'), cv2.COLOR_BGR2RGB)); from PIL import Image; ann.append(np.asarray(Image.open(f'{S}/r3work/data/DAVIS/Annotations/480p/{v}/{fr}.png')))
        for p in c: im.append(i); tk.append(p); assert rec[j][0] == v and rec[j][1] == p; inst.append(int(D[v][1][t].reshape(-1)[p])); j += 1
    im, tk = np.array(im), np.array(tk); cen = np.stack([(tk % 32 + .5) / 32, (tk // 32 + .5) / 18], 1)
    def masks(j):
        a = ann[im[j]]; m = (a == inst[j]); f = (a > 0) & (a != 255); q = cv2.dilate(f.astype(np.uint8), np.ones((5, 5), np.uint8)); lb, _ = ndimage.label(q); y, x = int(cen[j, 1] * a.shape[0]), int(cen[j, 0] * a.shape[1]); ids = np.unique(lb[m]) if lb[y, x] == 0 else [lb[y, x]]; return [m.astype(np.uint8), (f & np.isin(lb, ids)).astype(np.uint8)]
    return imgs, im, cen, masks, np.array([r[0] for r in rec]), (18, 32)


def look(shape, cen, z, g0, cap=32):
    """-> token grid, resized image size, crop offset in pixels"""
    gh, gw = g0; th, tw = (min(cap, int(round(gh * z))), min(cap, int(round(gw * z)))); H, W = max(th * 14, int(round(gh * z * 14))), max(tw * 14, int(round(gw * z * 14))); H, W = (th * 14 if abs(H - th * 14) < 8 else H), (tw * 14 if abs(W - tw * 14) < 8 else W)
    y = int(np.clip(round(cen[1] * H - th * 7), 0, H - th * 14)); x = int(np.clip(round(cen[0] * W - tw * 7), 0, W - tw * 14)); return (th, tw), (H, W), (y, x)


def rs(a, H, W): return cv2.resize(a, (W, H), interpolation=cv2.INTER_AREA if H < a.shape[0] else cv2.INTER_CUBIC)
def rsm(a, H, W): return cv2.resize(a.astype(np.float32), (W, H), interpolation=cv2.INTER_AREA if H < a.shape[0] else cv2.INTER_LINEAR)


if __name__ == '__main__':
    import torch, torch.nn.functional as F, timm, safetensors.torch as sf, gh; S, st, ZO = sys.argv[1], sys.argv[2], [float(x) for x in sys.argv[3].split(',')]; mx = int(sys.argv[4]) if len(sys.argv) > 4 else 10 ** 9; os.environ.setdefault('KK_ROOT', S + '/r3work'); torch.cuda.set_per_process_memory_fraction(0.25); dev = 'cuda'; t0 = time.time()
    imgs, im, cen, masks, grp, g0 = base(S, st); n = len(im); sel = np.arange(n) if n <= mx else np.sort(np.random.default_rng(0).permutation(n)[:mx]); vit = timm.create_model('vit_small_patch14_reg4_dinov2.lvd142m', pretrained=False, dynamic_img_size=True, num_classes=0); vit.load_state_dict(sf.load_file(S + '/data/dinov2_vits14_reg4.safetensors')); vit = vit.to(dev).eval(); mean = torch.tensor([.485, .456, .406], device=dev)[None, :, None, None]; std = torch.tensor([.229, .224, .225], device=dev)[None, :, None, None]
    def enc(x):
        with torch.no_grad(): x = torch.from_numpy(np.stack(x)).to(dev).permute(0, 3, 1, 2).float() / 255; return vit.forward_features((x.clamp(0, 1) - mean) / std)[:, vit.num_prefix_tokens:]
    for z in ZO:
        (th, tw), (H, W), _ = look(None, (0.5, 0.5), z, g0); whole = (H == th * 14 and W == tw * 14); units = np.unique(im[sel]) if whole else np.arange(len(sel)); fe = np.zeros((len(units), th, tw, 384), np.float16); U = {int(u): k for k, u in enumerate(units)}; where = np.array([U[int(im[j])] for j in sel]) if whole else np.arange(len(sel)); pk = np.zeros(len(sel), int); off = np.zeros((len(sel), 2), int); C = []
        big = {}
        for k, j in enumerate(sel):
            _, _, (y, x) = look(None, cen[j], z, g0); off[k] = y, x; py, px = int(np.clip((cen[j, 1] * H - y) // 14, 0, th - 1)), int(np.clip((cen[j, 0] * W - x) // 14, 0, tw - 1)); pk[k] = py * tw + px; cv = []
            for m in masks(j): r = rsm(m, H, W).clip(0, 1); cv.append((r[y:y + th * 14, x:x + tw * 14].reshape(th, 14, tw, 14).mean((1, 3)).reshape(-1), r.sum() / 196))
            C.append(cv)
        for a in range(0, len(units), 32):
            x = []
            for q in range(a, min(a + 32, len(units))):
                i = units[q] if whole else im[sel[q]]
                if i not in big: big = {i: rs(imgs[i], H, W)} if not whole else {i: rs(imgs[i], H, W)}
                y0, x0 = (0, 0) if whole else off[q]; x.append(big[i][y0:y0 + th * 14, x0:x0 + tw * 14])
            fe[a:a + 32] = enc(x).half().cpu().numpy().reshape(-1, th, tw, 384)
        R = np.zeros((len(sel), th * tw), np.float32)                                              # response of the untrained springs, rho 0.01
        if whole:
            for q in range(0, len(units), 16):
                u = F.normalize(torch.from_numpy(fe[q:q + 16]).to(dev).float().reshape(-1, th * tw, 384), dim=-1); idx = [np.flatnonzero(where == q + b) for b in range(len(u))]; P = max(len(i) for i in idx); pp = torch.zeros(len(u), P, dtype=torch.long, device=dev)
                for b, i in enumerate(idx): pp[b, :len(i)] = torch.from_numpy(pk[i])
                r = gh.respond(gh.springs(u, gh.geom(th, tw, 2.0, u.device), 10.0), pp, 0.01).cpu().numpy()
                for b, i in enumerate(idx): R[i] = r[b, :len(i)]
        else:
            for q in range(0, len(sel), 16): u = F.normalize(torch.from_numpy(fe[q:q + 16]).to(dev).float().reshape(-1, th * tw, 384), dim=-1); R[q:q + 16] = gh.respond(gh.springs(u, gh.geom(th, tw, 2.0, u.device), 10.0), torch.from_numpy(pk[q:q + 16]).to(dev)[:, None], 0.01)[:, 0].cpu().numpy()
        tot = np.array([[m[1] for m in c] for c in C], np.float32); cov = np.stack([np.stack([m[0] for m in c]) for c in C]).astype(np.float16); edge = np.stack([off[:, 0] > 2, off[:, 0] < H - th * 14 - 2, off[:, 1] > 2, off[:, 1] < W - tw * 14 - 2], 1)
        np.savez(f'{S}/r4/looks/{st}_z{z:g}.npz', feat=fe, where=where, poke=pk, cov=cov, tot=tot, R=R, edge=edge, sel=sel, group=grp[sel], img=im[sel], grid=np.array([th, tw]), off=off, size=np.array([H, W])); print(st, z, 'grid', th, tw, 'looks', len(units), 'pokes', len(sel), 'poke inside its mask', round(float((cov[np.arange(len(sel)), 0, pk] > .5).mean()), 3), f'{time.time()-t0:.0f}s', flush=True)
