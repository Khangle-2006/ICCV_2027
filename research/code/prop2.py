"""Masks that other promptable systems propose for ONE click, kept on disk, so that every way of choosing among them is computed afterwards on identical masks.
Images, pokes and truths are those of our own scoring (clicksets.load). Every system runs with its official code, weights and preprocessing (image resized as it wants it); nothing of ours touches its masks.
  sam_b      SAM ViT-B            4 masks: the three for an ambiguous click, by the model's own predicted IoU, then the single one
  sam21_l, sam21_bp  SAM 2.1      4 masks in the same order
  unsamv2, unsamv2p  UnSAMv2(+)  20 masks: one for every granularity .1 ... 1.0 as in its evaluation code (logit above -1), then the same ten refined once with their own logits as in its demo (logit above 0)
usage: prop2.py S MODEL SET [part nparts]          env MAX RES FRAC SEALED DEVICE=cuda|cpu
stores per poke: U IoU with the truth at the size of the truth, Q predicted IoU, A share of the image, B the binary mask at 256 x 256 (bits), H the part of these 256 x 256 that shows the image, F the mask at the size of the truth (SpelkeBench only, 256 x 256)"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import HERE, ROOT, BIG
import sys, os, time, glob; S, model, st = sys.argv[1:4]; part, np_ = (int(sys.argv[4]), int(sys.argv[5])) if len(sys.argv) > 5 else (0, 1); HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); os.environ.setdefault('KK_ROOT', S + '/r3work'); mx = int(os.environ.get('MAX', 10 ** 9)); OUT = os.environ.get('RES', S + '/r5'); D = BIG; sys.argv = [sys.argv[0], S, st]
import numpy as np, torch, torch.nn.functional as F, clicksets; dev = os.environ.get('DEVICE', 'cuda'); G = [round(.1 * k, 1) for k in range(1, 11)]
if dev == 'cuda': torch.cuda.set_per_process_memory_fraction(float(os.environ.get('FRAC', '.25')))


class SamB:
    """SAM ViT-B through sam_one.py (embeddings on disk)"""
    K, thr = 4, [0.] * 4

    def __init__(s): import sam_one; s.m = sam_one.SamModel(); s.o = None

    def image(s, img): s.e = s.m.embed(img)

    def masks(s, c):
        e, size, sh = s.e; n = len(c); net = s.m.net; xy = torch.as_tensor(s.m.tf.apply_coords(np.array([[x * sh[1] - .5, y * sh[0] - .5] for x, y in c]), sh), dtype=torch.float, device=dev)[:, None]; sp, de = net.prompt_encoder(points=(xy, torch.ones(n, 1, dtype=torch.long, device=dev)), boxes=None, masks=None)
        lo, q = net.mask_decoder.predict_masks(image_embeddings=e[None], image_pe=net.prompt_encoder.get_dense_pe(), sparse_prompt_embeddings=sp, dense_prompt_embeddings=de); i = torch.cat([1 + q[:, 1:].argsort(1, descending=True), torch.zeros(n, 1, dtype=torch.long, device=dev)], 1); g = torch.arange(n, device=dev)[:, None]; return lo[g, i], q[g, i], (size[0] / 4, size[1] / 4)

    def up(s, lo, ms): return s.m.net.postprocess_masks(lo, s.e[1], ms)


class Sam2:
    """Meta's predictor for one image, all pokes of the image in one batch"""
    K, thr, CODE = 4, [0.] * 4, D + '/dl/sam21/code'; FILES = dict(sam21_l=('configs/sam2.1/sam2.1_hiera_l.yaml', D + '/dl/sam21/sam2.1_hiera_large.pt'), sam21_bp=('configs/sam2.1/sam2.1_hiera_b+.yaml', D + '/dl/sam21/sam2.1_hiera_base_plus.pt'))

    def __init__(s):
        sys.path[1:1] = [s.CODE]; sys.path.append(D + '/pylib'); from sam2.build_sam import build_sam2; from sam2.sam2_image_predictor import SAM2ImagePredictor; s.p = SAM2ImagePredictor(build_sam2(*s.FILES[model], device=dev))

    def image(s, img): s.p.set_image(np.ascontiguousarray(img)); s.sh = img.shape[:2]

    def points(s, c, r=1): xy = np.array([[[x * s.sh[1] - .5, y * s.sh[0] - .5]] for x, y in c]); _, xy, lab, _ = s.p._prep_prompts(xy, np.ones((len(c), 1)), None, None, True); return xy.repeat_interleave(r, 0), lab.repeat_interleave(r, 0)

    def masks(s, c): xy, lab = s.points(c); _, q, lo = s.p._predict(xy, lab, multimask_output=True, return_logits=True); _, q1, l1 = s.p._predict(xy, lab, multimask_output=False, return_logits=True); i = q.argsort(1, descending=True); g = torch.arange(len(c), device=dev)[:, None]; return torch.cat([lo[g, i], l1], 1), torch.cat([q[g, i], q1], 1), (256., 256.)

    def up(s, lo, ms): return F.interpolate(lo.float(), ms, mode='bilinear', align_corners=False)


class UnSam2(Sam2):
    """the authors' predictor: one mask per granularity"""
    K, thr, CODE = 20, [-1.] * 10 + [0.] * 10, D + '/dl/unsamv2/code/sam2'; FILES = dict(unsamv2=('configs/unsamv2_small.yaml', D + '/dl/unsamv2/unsamv2.ckpt'), unsamv2p=('configs/unsamv2_small.yaml', D + '/dl/unsamv2/unsamv2_plus.ckpt'))

    def masks(s, c):
        n = len(c); xy, lab = s.points(c, 10); g = torch.tensor(G, device=dev).repeat(n)[:, None]; _, q, lo = s.p._predict(xy, lab, multimask_output=True, return_logits=True, gra=g)                      # the mask does not depend on multimask_output (checked), only the value
        _, q2, l2 = s.p._predict(xy, lab, mask_input=lo, multimask_output=False, return_logits=True, gra=g); return torch.cat([lo.view(n, 10, 256, 256), l2.view(n, 10, 256, 256)], 1), torch.cat([q.view(n, 10), q2.view(n, 10)], 1), (256., 256.)


if __name__ == '__main__':
    t0 = time.time(); I, im, M, C, grp = clicksets.load(S, st, mx); im = np.asarray(im); U_ = np.unique(im)[part::np_]; mine = np.flatnonzero(np.isin(im, U_)); m = {'sam_b': SamB, 'sam21_l': Sam2, 'sam21_bp': Sam2, 'unsamv2': UnSam2, 'unsamv2p': UnSam2}[model](); K = m.K; n = len(mine); pos = {j: i for i, j in enumerate(mine)}; thr = torch.tensor(m.thr, device=dev)[None, :, None, None]
    R = dict(U=np.zeros((n, K), np.float32), Q=np.zeros((n, K), np.float32), A=np.zeros((n, K), np.float32), B=np.zeros((n, K, 256, 32), np.uint8), H=np.zeros((n, 2), np.float32)); full = st in ('spelke', 'spelke_all', 'spelke_offdev')
    if full: R['F'] = np.zeros((n, K, 256, 32), np.uint8)
    for a, k in enumerate(U_):
        js = mine[im[mine] == k]
        with torch.no_grad():
            m.image(I[k])
            for b in range(0, len(js), 3):
                jb = js[b:b + 3]; lo, q, h = m.masks([C[j][:2] for j in jb]); B = np.packbits((lo > thr).cpu().numpy(), axis=-1)
                for x, j in enumerate(jb):
                    i = pos[j]; X = m.up(lo[x:x + 1], M[j].shape)[0] > thr[0]; t = torch.from_numpy(np.ascontiguousarray(M[j])).to(dev); ok, t = t != -1, t == 1; R['U'][i] = ((X & t & ok).sum((1, 2)) / ((X | t) & ok).sum((1, 2)).clamp_min(1)).cpu().numpy(); R['A'][i] = X.float().mean((1, 2)).cpu().numpy(); R['Q'][i] = q[x].float().cpu().numpy(); R['B'][i] = B[x]; R['H'][i] = h
                    if full: R['F'][i] = np.packbits(X.cpu().numpy(), axis=-1)
        if a % 100 == 99: print(f'   {a + 1}/{len(U_)} images {time.time() - t0:.0f}s', flush=True)
    np.savez_compressed(f'{OUT}/prop_{st}_{model}_p{part}.npz', **R, idx=mine, im=im[mine], group=np.asarray(grp)[mine], click=np.array([C[j][:2] for j in mine])); U, Q = R['U'], R['Q']; f = lambda x: f'{100 * x.mean():.1f}'
    s = f'own choice {f(U[:, 0])} largest {f(U[np.arange(n), R["A"][:, :3].argmax(1)])} best of 3 {f(U[:, :3].max(1))} single {f(U[:, 3])}' if K == 4 else ' | '.join(f'{w}: by granularity ' + ' '.join(f(U[:, o + g]) for g in range(10)) + f', most confident {f(U[np.arange(n), o + Q[:, o:o + 10].argmax(1)])}, best of ten {f(U[:, o:o + 10].max(1))}' for w, o in (('first', 0), ('refined', 10)))
    print(f'{st} {model} {n} pokes {len(U_)} images | {s} | {time.time() - t0:.0f}s' + (f' peak {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB' if dev == 'cuda' else ''), flush=True)
