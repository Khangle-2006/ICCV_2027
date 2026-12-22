"""SAM ViT-B (official weights and code) under exactly the conditions of our own scores: same images, pokes, click simulator and measures. SAM sees the image at its own size (longer side 1,024 pixels) and its masks are
taken as they come: none of our looks, no pixel step of ours. One click: the three masks of the click, in the order of SAM's own predicted IoU (SAM_FIRST=max), or first the single mask that the model gives when only one is
asked for (SAM_FIRST=single). Further clicks: all clicks and the last mask go in, one mask comes out, as in the official use. The embedding of every image is kept, so that clicks cost little.
usage: sam_one.py S SET [part nparts]     SET: as in score9.py | spelke_off (official SpelkeBench file, env WHICH=dev|all) | click:SET (env NC=20 clicks)
env SAM_FIRST=max|single  SAM_SIDE=0 (the image as it is) | 256 (first reduced, as our network sees it)  RES TAG MAX SEALED M"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import HERE, ROOT, BIG
import sys, os, hashlib, glob; S, st = sys.argv[1:3]; part, np_ = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (0, 1); HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); os.environ.setdefault('KK_ROOT', S + '/r3work')
import numpy as np, torch, engine9 as e9; D = os.environ.get('SAM_DIR', BIG); CODE = glob.glob(D + '/dl/sam/code/segment-anything-*')[0]; sys.path.append(CODE); FIRST, SIDE = os.environ.get('SAM_FIRST', 'max'), int(os.environ.get('SAM_SIDE', 0)); KEEP = f'{D}/feat/sam_b_{SIDE}'; os.makedirs(KEEP, exist_ok=True); dev = 'cuda'


class SamModel:
    """the interface of engine9.Model that the scoring scripts use: start, click, answer, several"""
    ps = 16

    def __init__(s):
        from segment_anything.build_sam import build_sam_vit_b; from segment_anything.utils.transforms import ResizeLongestSide
        s.net = build_sam_vit_b(None); s.net.load_state_dict(torch.load(f'{D}/weights/sam_vit_b_01ec64.pth', map_location='cpu', weights_only=True)); s.net = s.net.to(dev).eval(); s.tf = ResizeLongestSide(1024); s.mem = {}

    @torch.no_grad()
    def embed(s, img):
        """-> embedding of the image (kept on disk under the hash of its pixels), size of the picture inside SAM's square, size of the picture as given to SAM"""
        x = e9.plain(img, SIDE) if SIDE else img; sh = x.shape[:2]; k = hashlib.sha1(np.ascontiguousarray(img).tobytes() + repr(img.shape).encode()).hexdigest(); f = f'{KEEP}/{k}.npy'; size = s.tf.get_preprocess_shape(*sh, 1024)
        if k not in s.mem:
            if not os.path.exists(f):
                y = s.tf.apply_image(x); assert y.shape[:2] == size; e = s.net.image_encoder(s.net.preprocess(torch.as_tensor(y, device=dev).permute(2, 0, 1)[None].float()))[0].float().cpu().numpy(); np.save(f'{f}.{os.getpid()}.tmp.npy', e); os.replace(f'{f}.{os.getpid()}.tmp.npy', f)
            if len(s.mem) > 40: s.mem.clear()
            s.mem[k] = torch.from_numpy(np.load(f)).to(dev)
        return s.mem[k], size, sh

    def start(s, images, im, clicks): return dict(O=[dict(e=s.embed(images[i]), c=[c[0]], low=None, out=None) for i, c in zip(im, clicks)])

    def click(s, st, new):
        for o, c in zip(st['O'], new):
            if c is not None: o['c'].append(c); o['out'] = None

    @torch.no_grad()
    def run(s, o):
        """-> logits at low resolution (masks x 256 x 256) and predicted IoU, the answer first"""
        if o['out'] is None:
            e, size, sh = o['e']; xy = np.array([[(x * sh[1] - .5), (y * sh[0] - .5)] for x, y, _ in o['c']]); xy = torch.as_tensor(s.tf.apply_coords(xy, sh), dtype=torch.float, device=dev)[None]; lab = torch.tensor([[int(bool(c[2])) for c in o['c']]], device=dev); one = len(o['c']) == 1
            sp, de = s.net.prompt_encoder(points=(xy, lab), boxes=None, masks=None if one else o['low'][None, None]); lo, q = s.net.mask_decoder.predict_masks(image_embeddings=e[None], image_pe=s.net.prompt_encoder.get_dense_pe(), sparse_prompt_embeddings=sp, dense_prompt_embeddings=de); lo, q = lo[0], q[0]                # mask 0 is the single mask, 1 to 3 are the three of multimask_output
            i = (1 + q[1:].argsort(descending=True)).tolist(); i = ([0] + i if FIRST == 'single' else i) if one else [0]; o['out'] = lo[i], q[i]; o['low'] = lo[i[0]]
        return o['out']

    def up(s, lo, o, size): return s.net.postprocess_masks(lo[None], o['e'][1], size)[0] > 0

    def answer(s, st, size, token=False, seen=None): r = [s.run(o) for o in st['O']]; return torch.stack([s.up(a[0][:1], o, size)[0] for a, o in zip(r, st['O'])]), dict(value=torch.stack([a[1][0] for a in r]))

    def several(s, st, size, m=3):
        """m answers; SAM has three for one click (four with the single one), after that the last is repeated"""
        o = []
        for q in st['O']: a = s.up(s.run(q)[0], q, size); o.append(a[[min(k, len(a) - 1) for k in range(m)]])
        return torch.stack(o, 1), None


if __name__ == '__main__':
    import runpy; e9.Model = lambda *a, **k: SamModel(); os.environ.setdefault('TAG', 'sam_b' + ('' if FIRST == 'max' else '_' + FIRST) + (f'_{SIDE}' if SIDE else ''))                    # the scoring scripts themselves stay the same
    if st == 'spelke_off': sys.argv = [HERE + '/official.py', S, 'sam', 'none', os.environ.get('WHICH', 'dev'), str(part), str(np_)]
    elif st.startswith('click:'): sys.argv = [HERE + '/noc.py', S, 'sam', 'none', st[6:], os.environ.get('NC', '20'), os.environ.get('MAX', str(10 ** 9)), str(part), str(np_)]
    else: sys.argv = [HERE + '/score9.py', S, 'sam', 'none', st, str(part), str(np_)]
    runpy.run_path(sys.argv[0], run_name='__main__')
