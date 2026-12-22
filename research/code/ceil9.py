"""How much of the gap between the chosen and the best region comes from learning the value from motion instead of annotated masks? The cross-look layers are trained
further on human masks of the dev sets themselves, five folds by image (DAVIS: by clip), always scored on the fold left out. A diagnosis only: nothing of it is used by the method.
usage: ceil9.py S DEVFILE STAGE2"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import HERE, ROOT, BIG
import sys, os; S, df, s2 = sys.argv[1:4]; sys.path.insert(0, HERE); _a = sys.argv; sys.argv = [_a[0], S, 'x', '0', 'x']; import numpy as np, torch, torch.nn.functional as F, stage9, nets9 as n9; sys.argv = _a; from engine9 import load_across; dev = 'cuda'; torch.cuda.set_per_process_memory_fraction(.25); OUT = stage9.OUT
D = torch.load(f'{OUT}/{df}.pt', map_location='cpu', weights_only=False); sets = list(D); X = {}
for st in sets:
    d = D[st]; im = np.load(f'{S}/r4/looks/{st}_z1.npz')['img']; assert len(im) == len(d['q']); im = np.unique(np.asarray(d['group']).astype(str), return_inverse=True)[1] if st == 'davis_train' else im; X[st] = dict(z=d['z'].to(dev).float(), q=d['q'].to(dev).float(), w=d['w'].to(dev).float(), I=d['iou'][:, :, 0].to(dev).float(), ks=d['ks'].to(dev), zoom=d['zoom'].to(dev).float(), fold=torch.from_numpy(im % 5).to(dev))


def score(net, d, j):
    net.eval()
    with torch.no_grad(): q = torch.cat([net({k: d[k][i] for k in ('z', 'q', 'w')}, torch.ones(len(i), 4, dtype=torch.bool, device=dev), d['ks'], d['zoom']) for i in j.split(128)]).reshape(len(j), -1)
    net.train(); return d['I'][j].reshape(len(j), -1)[torch.arange(len(j), device=dev), q.argmax(1)]


def tune(tr, steps, lr, scratch=False, seed=0, regret=True):
    torch.manual_seed(seed); net = load_across(S, f'{OUT}/{s2}.pt')
    if scratch: [m.reset_parameters() for m in net.modules() if hasattr(m, 'reset_parameters')]
    net.train(); opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=.05); sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=.1)
    for st in range(steps):
        l = 0
        for d, j in tr:
            i = j[torch.randint(0, len(j), (24,), device=dev)]; q = net({k: d[k][i] for k in ('z', 'q', 'w')}, torch.ones(len(i), 4, dtype=torch.bool, device=dev), d['ks'], d['zoom']); I = d['I'][i].clamp(0, 1); l1 = F.binary_cross_entropy_with_logits(q, I); qs, Is = q.reshape(len(i), -1), I.reshape(len(i), -1); l = l + l1 + (regret * (Is.amax(-1) - (torch.softmax(4 * qs, -1) * Is).sum(-1)).mean())
        opt.zero_grad(set_to_none=True); l.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); sch.step()
    return net


base = load_across(S, f'{OUT}/{s2}.pt'); al = {st: torch.arange(len(X[st]['q']), device=dev) for st in sets}; print(f'{"trained on motion only":52s}', ' '.join(f'{st} {100 * score(base, X[st], al[st]).mean().item():.1f}' for st in sets)); print(f'{"best region":52s}', ' '.join(f'{st} {100 * X[st]["I"].amax((1, 2)).mean().item():.1f}' for st in sets), flush=True)
import json; J = {'motion only': [100 * score(base, X[st], al[st]).mean().item() for st in sets], 'best region': [100 * X[st]['I'].amax((1, 2)).mean().item() for st in sets], 'sets': sets}
for nm, steps, lr, scr, reg in (('+ human masks, value error, 300 steps', 300, 2e-4, False, False), ('+ human masks, fine-tuned, 300 steps', 300, 2e-4, False, True), ('+ human masks, value error, 800 steps', 800, 3e-4, False, False)):
    R = {st: torch.zeros(len(X[st]['q']), device=dev) for st in sets}
    for f in range(5):
        net = tune([(X[st], torch.nonzero(X[st]['fold'] != f)[:, 0]) for st in sets], steps, lr, scr, regret=reg)
        for st in sets: j = torch.nonzero(X[st]['fold'] == f)[:, 0]; R[st][j] = score(net, X[st], j)
    print(f'{nm:52s}', ' '.join(f'{st} {100 * R[st].mean().item():.1f}' for st in sets), flush=True); J[nm] = [100 * R[st].mean().item() for st in sets]; json.dump(J, open(f'{OUT}/ceil_{s2}.json', 'w'), indent=1)
