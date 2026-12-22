"""What the decoder of a promptable segmenter knows about one click, kept so that its score head can be fitted again to labels of motion (sam_refit.py): the strongest rival of our belief as a chooser, the same training signal without our method.
usage: sam_tokens.py S MODEL SET [part nparts]        MODEL sam_b | sam21_l       SET motion_fit (the frames that our own model is trained on, PER random pokes on what moves in each; labels as in motset.py) or any set of clicksets.py
env MAX RES FRAC SEALED PER=4        official code and weights; the encoder runs in half precision on the GPU, the decoder in single precision
-> tok_{SET}_{MODEL}_p{part}.npz, per poke and in the order of the model's three masks: I input of the score head (256), H the three mask tokens (3 x 256), Q predicted IoU, A share of the image, U IoU with the label (undecided pixels left out), idx, im, group, click"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import HERE, ROOT, BIG
import sys, os, time; S, model, st = sys.argv[1:4]; part, np_ = (int(sys.argv[4]), int(sys.argv[5])) if len(sys.argv) > 5 else (0, 1); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); OUT = os.environ.get('RES', S + '/r5'); mx = int(os.environ.get('MAX', 10 ** 9)); PER = int(os.environ.get('PER', 4)); ARGV = list(sys.argv)
import prop2, numpy as np, torch, clicksets; dev = 'cuda'; t0 = time.time()


@torch.no_grad()
def fit_set(seed=0, sure=2.):
    """motset.load for the training clips, several pokes per frame"""
    sys.path.insert(0, HERE); import gh, aug9, motset
    D = aug9.Aug(S, [f'p{i}' for i in range(6)], dev='cpu', held=False, bb=motset.Bare()); idx = D.mov; g = torch.Generator().manual_seed(seed); I, im, M, C, K = [], [], [], [], []
    for a in range(0, len(idx), 64):
        j = idx[a:a + 64]; b = len(j); _, y, v, pw = D.window(j, 32, torch.ones(b), g); H = y.shape[1]; y, v, pw = y.permute(0, 1, 3, 4, 2).reshape(b, H, 1024, 2), v.reshape(b, H, 1024), pw.reshape(b, 1024); ok = pw.sum(1) > 0; pk = torch.multinomial(pw + 1e-12, PER, replacement=True, generator=g); l, on = gh.evidence(y, v, pk); l = gh.connect(l, pk, 32, 32)
        for q in range(b):
            if not ok[q]: continue
            new = False
            for p_ in range(PER):
                if not on[q, p_]: continue
                t = l[q, p_].reshape(32, 32); m = torch.where(t > sure, 1, torch.where(t < -sure, 0, -1)).to(torch.int8)
                if int((m == 1).sum()) < 1: continue
                p = int(pk[q, p_]); m[p // 32, p % 32] = 1
                if not new: I.append(D.img[j[q]].numpy()); new = True
                im.append(len(I) - 1); M.append(m.repeat_interleave(8, 0).repeat_interleave(8, 1).numpy()); C.append(((p % 32 + .5) / 32, (p // 32 + .5) / 32)); K.append(int(D.clip[j[q]]))
    return I, np.array(im), M, np.array(C), np.array(K)


I, im, M, C, grp = fit_set() if st == 'motion_fit' else clicksets.load(S, st, mx); im = np.asarray(im)
if st == 'motion_fit' and mx < 10 ** 9: k = np.flatnonzero(im < mx); im, M, C, grp = im[k], [M[i] for i in k], C[k], grp[k]
U_ = np.unique(im)[part::np_]; mine = np.flatnonzero(np.isin(im, U_)); n = len(mine); pos = {j: i for i, j in enumerate(mine)}; print(f'{st} {model}: {len(U_)} images, {n} pokes, loaded in {time.time() - t0:.0f}s', flush=True); m = (prop2.SamB if model == 'sam_b' else prop2.Sam2)(); dec = m.m.net.mask_decoder if model == 'sam_b' else m.p.model.sam_mask_decoder; got = {}
dec.iou_prediction_head.register_forward_hook(lambda mod, a, o: got.__setitem__('I', a[0].detach())); [mlp.register_forward_hook(lambda mod, a, o, i=i: got.__setitem__(i, a[0].detach())) for i, mlp in enumerate(dec.output_hypernetworks_mlps)]


def image(img):
    if model != 'sam_b':
        with torch.autocast('cuda', dtype=torch.float16): m.image(img)
        m.p._features = {k: [x.float() for x in v] if isinstance(v, (list, tuple)) else v.float() for k, v in m.p._features.items()}; return
    import hashlib; f = f'{prop2.D}/feat/sam_b_0/{hashlib.sha1(np.ascontiguousarray(img).tobytes() + repr(img.shape).encode()).hexdigest()}.npy'; s = m.m
    if os.path.exists(f): m.image(img); return
    sh = img.shape[:2]; y = s.tf.apply_image(img)
    with torch.autocast('cuda', dtype=torch.float16): e = s.net.image_encoder(s.net.preprocess(torch.as_tensor(y, device=dev).permute(2, 0, 1)[None].float()))[0]
    m.e = e.float(), s.tf.get_preprocess_shape(*sh, 1024), sh


def masks(c):
    """-> logits at low resolution, predicted IoU: the three masks for an ambiguous click, in the order of the network"""
    if model != 'sam_b': xy, lab = m.points(c); _, q, lo = m.p._predict(xy, lab, multimask_output=True, return_logits=True); return lo, q
    e, size, sh = m.e; k = len(c); net = m.m.net; xy = torch.as_tensor(m.m.tf.apply_coords(np.array([[x * sh[1] - .5, y * sh[0] - .5] for x, y in c]), sh), dtype=torch.float, device=dev)[:, None]; sp, de = net.prompt_encoder(points=(xy, torch.ones(k, 1, dtype=torch.long, device=dev)), boxes=None, masks=None)
    lo, q = net.mask_decoder.predict_masks(image_embeddings=e[None], image_pe=net.prompt_encoder.get_dense_pe(), sparse_prompt_embeddings=sp, dense_prompt_embeddings=de); return lo[:, 1:], q[:, 1:]


R = dict(I=np.zeros((n, 256), np.float16), H=np.zeros((n, 3, 256), np.float16), Q=np.zeros((n, 3), np.float32), A=np.zeros((n, 3), np.float32), U=np.zeros((n, 3), np.float32))
for a, k in enumerate(U_):
    js = mine[im[mine] == k]
    with torch.no_grad():
        image(I[k])
        for b in range(0, len(js), 8):
            jb = js[b:b + 8]; lo, q = masks([C[j][:2] for j in jb])
            for x, j in enumerate(jb):
                i = pos[j]; X = m.up(lo[x:x + 1].float(), M[j].shape)[0] > 0; t = torch.from_numpy(np.ascontiguousarray(M[j])).to(dev); ok, t = t != -1, t == 1; R['U'][i] = ((X & t & ok).sum((1, 2)) / ((X | t) & ok).sum((1, 2)).clamp_min(1)).cpu().numpy(); R['A'][i] = X.float().mean((1, 2)).cpu().numpy(); R['Q'][i] = q[x].float().cpu().numpy(); R['I'][i] = got['I'][x].float().cpu().numpy(); R['H'][i] = torch.stack([got[c][x] for c in (1, 2, 3)]).float().cpu().numpy()
    if a % 500 == 499: print(f'   {a + 1}/{len(U_)} images {time.time() - t0:.0f}s', flush=True)
np.savez_compressed(f'{OUT}/tok_{st}_{model}_p{part}.npz', **R, idx=mine, im=im[mine], group=np.asarray(grp)[mine], click=np.array([C[j][:2] for j in mine])); U, Q = R['U'], R['Q']
print(f'{st} {model} {n} pokes {len(U_)} images | own choice {100 * U[np.arange(n), Q.argmax(1)].mean():.1f}, best of 3 {100 * U.max(1).mean():.1f}, by index ' + ' '.join(f'{100 * v:.1f}' for v in U.mean(0)) + f' | {time.time() - t0:.0f}s peak {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB', flush=True)
