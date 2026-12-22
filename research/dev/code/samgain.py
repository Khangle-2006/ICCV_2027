"""A model of what moves along chooses among SAM's masks. SAM ViT-B gives three masks for the click (and a fourth, its single one); the belief of LIGH, learned from video, says how much of every mask moves with the poked point:
V(A) = sum over looks l and stops k of p_lk IoU(A, region k of look l), the expected IoU of mask A under the average belief of the looks taken. The mask is put on the tokens of every look by exact area.
Controls: the same choice made by any model that only gives an answer T, by IoU(A, T) (untrained growth, the mask decoder, LIGH's own answer without its belief), and the smallest, middle and largest of the three masks.
usage: sampick.py S KIND MODEL SET [part nparts]     KIND ours: MODEL = READER+STAGE2 | rule: MODEL = READER@threshold | dec: MODEL = checkpoint       env MAX FRAC RES TAG BS
With the answer T of the model SAM can also be asked again: the click and the box around T (one mask), the click and T as a mask prompt, all three together; these are masks 5 to 7 of every record.
stores per object: U IoU of the four masks with the truth (SAM's order: by predicted IoU, the single one last), Q SAM's values, V and W the expected IoU under the average belief and under that of the trusted look, J IoU with T, A areas, T the IoU of T
itself and its value"""
import sys, os, time; S, kind, model, st = sys.argv[1:5]; part, np_ = (int(sys.argv[5]), int(sys.argv[6])) if len(sys.argv) > 6 else (0, 1); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); OUT = os.environ.get('RES', S + '/r5'); os.environ.setdefault('KK_ROOT', S + '/r3work'); mx = int(os.environ.get('MAX', 10 ** 9)); sys.argv = [sys.argv[0], S, st]
import numpy as np, torch, cv2, engine9 as e9, sets5, clicksets, sam_one; torch.cuda.set_per_process_memory_fraction(float(os.environ.get('FRAC', '.25'))); t0 = time.time(); I, im, M, C, grp = clicksets.load(S, st, mx); im = np.asarray(im); mine = np.arange(len(M))[part::np_]
if kind == 'ours': m = e9.Model(S, *model.split('+'))
elif kind == 'rule': import runpy; _run, runpy.run_path, sys.argv = runpy.run_path, lambda *a, **k: None, [sys.argv[0], S, model.split('@')[0], st, model.split('@')[1]]; import rule_one; runpy.run_path = _run; m = e9.Model(S, model.split('@')[0])                # rule_one puts its model into engine9 and starts a scoring script, which is not wanted here
else: sys.argv = [sys.argv[0], S, model, st]; import dec_one; m = dec_one.DecModel(S, model)
sam = sam_one.SamModel(); sam.net.image_encoder = type('Gone', (torch.nn.Module,), dict(img_size=1024))()                # the embeddings are on disk


@torch.no_grad()
def four(img, clicks):
    """SAM's four masks as logits, the three of an ambiguous click by predicted IoU, then the single one"""
    e, size, sh = sam.embed(img); n = len(clicks); xy = torch.as_tensor(sam.tf.apply_coords(np.array([[x * sh[1] - .5, y * sh[0] - .5] for x, y, _ in clicks]), sh), dtype=torch.float, device='cuda')[:, None]; sp, de = sam.net.prompt_encoder(points=(xy, torch.ones(n, 1, dtype=torch.long, device='cuda')), boxes=None, masks=None)
    lo, q = sam.net.mask_decoder.predict_masks(image_embeddings=e[None], image_pe=sam.net.prompt_encoder.get_dense_pe(), sparse_prompt_embeddings=sp, dense_prompt_embeddings=de); i = torch.cat([1 + q[:, 1:].argsort(1, descending=True), torch.zeros(n, 1, dtype=torch.long, device='cuda')], 1); g = torch.arange(n, device='cuda')[:, None]; return lo[g, i], q[g, i], size


@torch.no_grad()
def again(img, click, T):
    """SAM asked once more with the answer T (boolean, size of the truth): click + box, click + mask, click + box + mask -> 3 logits, 3 predicted IoU"""
    e, size, sh = sam.embed(img); pt = torch.as_tensor(sam.tf.apply_coords(np.array([[click[0] * sh[1] - .5, click[1] * sh[0] - .5]]), sh), dtype=torch.float, device='cuda')[None]; lab = torch.ones(1, 1, dtype=torch.long, device='cuda'); y, x = np.nonzero(T); ky, kx = size[0] / T.shape[0], size[1] / T.shape[1]
    if not len(y): y, x = np.array([int(click[1] * T.shape[0])]), np.array([int(click[0] * T.shape[1])])
    box = torch.tensor([[x.min() * kx, y.min() * ky, (x.max() + 1) * kx, (y.max() + 1) * ky]], dtype=torch.float, device='cuda'); h, w = int(np.ceil(size[0] / 4)), int(np.ceil(size[1] / 4)); P = np.full((256, 256), -8., np.float32); P[:h, :w] = cv2.resize(T.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA) * 16 - 8; P = torch.from_numpy(P).cuda()[None, None]; o = []
    for b, p in ((box, None), (None, P), (box, P)):
        sp, de = sam.net.prompt_encoder(points=(pt, lab), boxes=b, masks=p); lo, q = sam.net.mask_decoder.predict_masks(image_embeddings=e[None], image_pe=sam.net.prompt_encoder.get_dense_pe(), sparse_prompt_embeddings=sp, dense_prompt_embeddings=de); o.append((lo[0, 0], q[0, 0]))
    return torch.stack([a for a, _ in o]), torch.stack([b for _, b in o])


def big(lo, size, ms):
    a, b = size[0] / ms[0] / 4, size[1] / ms[1] / 4; return cv2.warpAffine(lo, np.array([[b, 0, .5 * b - .5], [0, a, .5 * a - .5]]), (ms[1], ms[0]), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE) > 0


@torch.no_grad()
def on_tokens(A, size, win, th, tw, ps):
    """share of every token that the mask covers (A: n x 256 x 256 logits of SAM, win: y, x, H, W of the look) -> n x th*tw, and the area of the whole mask in tokens of this look"""
    h, w = size[0] / 4, size[1] / 4; B = (A > 0).double(); B = B * (torch.arange(256, device=A.device) + .5 < h)[:, None] * (torch.arange(256, device=A.device) + .5 < w); J = torch.nn.functional.pad(B.cumsum(1).cumsum(2), (1, 0, 1, 0)); y, x, H, W = (float(v) for v in win[:4])
    ry, rx = ((torch.arange(th + 1, device=A.device, dtype=torch.double) * ps + y) / H * h).clamp(0, 256), ((torch.arange(tw + 1, device=A.device, dtype=torch.double) * ps + x) / W * w).clamp(0, 256)
    def at(J, r, d): i = r.floor().long().clamp(max=255); f = (r - i).reshape([-1 if k == d else 1 for k in range(3)]); return J.index_select(d, i) * (1 - f) + J.index_select(d, i + 1) * f
    K = at(at(J, ry, 1), rx, 2); s = K[:, 1:, 1:] - K[:, :-1, 1:] - K[:, 1:, :-1] + K[:, :-1, :-1]; unit = (h / H * ps) * (w / W * ps); return (s / unit).clamp(0, 1).reshape(len(A), -1).float(), (B.sum((1, 2)) / unit).float()


R = {k: np.zeros((len(mine), n), np.float32) for k, n in dict(U=7, Q=7, V=7, W=7, J=7, A=7, T=2).items()}; pos = {j: i for i, j in enumerate(mine)}; g_ = {}; done = 0; BS = int(os.environ.get('BS', 8))
for j in mine: g_.setdefault((I[im[j]].shape[:2], M[j].shape), []).append(j)
for (sh, ms), q in g_.items():
    for a in range(0, len(q), BS):
        js = q[a:a + BS]; s = m.start(I, im[js], [[C[j]] for j in js]); T, o = m.answer(s, ms); T = T.cpu().numpy()
        if kind != 'dec': rd = m.read(s); v, ks, zo = m.values(s, rd); qv = torch.where(v > -1e3, torch.sigmoid(v.float()), torch.zeros_like(v)); p, _ = e9.belief(qv, ks); best = qv.amax(2).argmax(1)
        for b, j in enumerate(js):
            lo, pq, size = four(I[im[j]], [C[j]]); l2, q2 = again(I[im[j]], C[j], T[b]); lo, pq = torch.cat([lo[0], l2]), torch.cat([pq[0], q2]); V, Vt = torch.zeros(7, device='cuda'), torch.zeros(7, device='cuda')
            for l, (L, r) in enumerate(zip(s['L'], rd) if kind != 'dec' else ()):
                if float(p[b, l].sum()) <= 0: continue
                x, area = on_tokens(lo, size, L['w'][b], L['th'], L['tw'], m.ps); K = p.shape[-1]; sh_ = r['shell'][b].long(); c = torch.zeros(7, K + 1, device='cuda').index_add_(1, sh_.clamp(0, K), x)[:, :K].cumsum(1); n = torch.zeros(K + 1, device='cuda').index_add_(0, sh_.clamp(0, K), torch.ones_like(x[0]))[:K].cumsum(0); iou = c / (n[None] + area[:, None] - c).clamp_min(1e-6); e = (iou * p[b, l][None].float()).sum(1); V += e
                if l == int(best[b]): Vt = e / p[b, l].sum().float().clamp_min(1e-9)
            if kind != 'dec': V = V / p[b].sum().float().clamp_min(1e-9)
            X = [big(x_, size, ms) for x_ in lo.cpu().numpy()]; i = pos[j]; R['U'][i] = [sets5.iou(x_, M[j]) for x_ in X]; R['J'][i] = [(x_ & T[b]).sum() / max(1, (x_ | T[b]).sum()) for x_ in X]; R['A'][i] = [x_.mean() for x_ in X]; R['Q'][i], R['V'][i], R['W'][i], R['T'][i] = pq.cpu().numpy(), V.cpu().numpy(), Vt.cpu().numpy(), (sets5.iou(T[b], M[j]), float(o['value'][b]))
        done += len(js)
        if done // 200 != (done - len(js)) // 200: print(f'   {done}/{len(mine)} {time.time() - t0:.0f}s', flush=True)
tag = os.environ.get('TAG', model); gr = np.asarray(grp)[mine]; np.savez(f'{OUT}/samgain_{st}_{tag}_p{part}.npz', **R, idx=mine, group=gr); U, Q, V, W, J, A = (R[k] for k in 'UQVWJA'); k = np.arange(len(U)); f = lambda x: f'{100 * x.mean():.1f}'; by = lambda s_: f(U[k, s_.argmax(1)]); o = A[:, :3].argsort(1)
print(f'{st} {tag} {len(U)} objects | SAM: its own choice {f(U[:, 0])}, single {f(U[:, 3])}, smallest {f(U[k, o[:, 0]])}, middle {f(U[k, o[:, 1]])}, largest {f(U[k, o[:, 2]])}, best of 3 {f(U[:, :3].max(1))}, of 4 {f(U[:, :4].max(1))} | {tag} alone {f(R["T"][:, 0])} | chooses among 3 by the belief {by(V[:, :3])}, of the trusted look {by(W[:, :3])}, by its answer {by(J[:, :3])}, belief x SAM {by(V[:, :3] * Q[:, :3])} | asked again with the box {f(U[:, 4])}, the mask {f(U[:, 5])}, both {f(U[:, 6])}; the best by the belief among 3 and box {by(np.where(np.isin(np.arange(7), (0, 1, 2, 4)), V, -1))}, among 3 and both {by(np.where(np.isin(np.arange(7), (0, 1, 2, 6)), V, -1))}, among all {by(V)}, by its answer among 3 and box {by(np.where(np.isin(np.arange(7), (0, 1, 2, 4)), J, -1))}, best of 3 and box {f(U[:, [0, 1, 2, 4]].max(1))} | {time.time() - t0:.0f}s', flush=True)
