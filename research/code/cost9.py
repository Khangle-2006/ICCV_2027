"""What does an answer cost? The released file on one 480 x 640 image: parameters, memory of the weights, peak memory and time, for 1 to 4 looks (forced) and for every further step; then the mask-decoder
control with the same frozen tokens. Run it on an idle device.   usage: cost9.py S RELEASED_WEIGHTS BACKBONE_FILE OUT.json [DECODER]     env DEVICE=cuda|cpu, N (repeats)"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import HERE, ROOT, BIG
import sys, os, time, json; S, ck, bbf, out = sys.argv[1:5]; dec = sys.argv[5] if len(sys.argv) > 5 else None; sys.path[:0] = [ROOT + '/code', HERE]; import numpy as np, torch, ligh; dev = os.environ.get('DEVICE', 'cuda'); N = int(os.environ.get('N', 15)); gpu = dev == 'cuda'; rng = np.random.default_rng(0); torch.set_grad_enabled(False)
img = np.clip(np.cumsum(np.cumsum(rng.normal(size=(480, 640, 3)), 0), 1) * .5 + 128, 0, 255).astype(np.uint8); sync = torch.cuda.synchronize if gpu else lambda: None; MB = 2 ** 20; R = dict(device=torch.cuda.get_device_name() if gpu else 'cpu', torch=torch.__version__)
def clock(f, n=N, warm=3):
    for _ in range(warm): f()
    t = []
    for _ in range(n): sync(); a = time.perf_counter(); f(); sync(); t.append(time.perf_counter() - a)
    return round(float(np.median(t)) * 1000, 1)
def later(make, f, n=N):
    """time of a step that needs a fresh scene"""
    t = []
    for i in range(n + 2): s = make(); sync(); a = time.perf_counter(); f(s); sync(); t.append(time.perf_counter() - a)
    return round(float(np.median(t[2:])) * 1000, 1)
def peak(f):
    if not gpu: return None
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); f(); return round(torch.cuda.max_memory_allocated() / MB, 1)


net = ligh.LIGH.load(ck, bbf, device=dev); P = lambda m: sum(p.numel() for p in m.parameters()); size = lambda m: round(sum(p.numel() * p.element_size() for p in m.parameters()) / MB, 1)
R['parameters'] = dict(frozen=P(net.tokens), springs_and_reader=P(net.springs) + P(net.reader), across=P(net.across)); R['weights_MB'] = dict(frozen=size(net.tokens), learned=size(net.springs) + size(net.reader) + size(net.across)); print(R, flush=True)
again, ligh.Scene._look_again = ligh.Scene._look_again, lambda s: [s._take(i) for i in range(len(s.looks)) if s.looks[i] is None and sum(l is not None for l in s.looks) < s.max_looks] and None
for n in (1, 2, 3, 4): f = lambda: net.look(img, (.5, .5), looks=n).answer(); R[f'looks_{n}'] = dict(ms=clock(f), peak_MB=peak(f)); print(n, 'looks', R[f'looks_{n}'], flush=True)
two = lambda: net.look(img, (.5, .5), looks=2); R['two_looks_then'] = dict(answer_tokens=later(two, lambda s: s.answer(pixels=False)), answer_pixels=later(two, lambda s: s.answer()), alternatives_3=later(two, lambda s: s.alternatives(3)), question_and_reply=later(two, lambda s: (q := s.ask()) is not None and s.reply(q, True)), next_click=later(two, lambda s: s.click((.55, .52), inside=False))); print(R['two_looks_then'], flush=True); ligh.Scene._look_again = again
if dec and gpu:
    del net; torch.cuda.empty_cache(); a = sys.argv; sys.argv = ['dec_one.py', S, dec, 'spelke_dev']; import dec_one; sys.argv = a; m = dec_one.DecModel(S, dec); R['decoder'] = dict(parameters=P(m.net), weights_MB=size(m.net)); import engine9 as e9; Z = e9.ZO
    for n in (1, 2, 3, 4): e9.ZO = Z[:n]; f = lambda: m.answer(m.start([img], [0], [[(.5, .5, 1)]]), (480, 640)); R['decoder'][f'looks_{n}'] = dict(ms=clock(f), peak_MB=peak(f)); print('decoder', n, 'looks', R['decoder'][f'looks_{n}'], flush=True)
json.dump(R, open(out, 'w'), indent=1); print('written', out)
