import torch, sys
for f in sys.argv[1:]:
    c = torch.load(f, map_location='cpu', weights_only=True); c = c.get('model', c); n = {}
    for k, v in c.items(): n[k.split('.')[0]] = n.get(k.split('.')[0], 0) + v.numel()
    print(f.split('/')[-1], f'{sum(n.values()) / 1e6:.1f} M', {k: round(v / 1e6, 2) for k, v in n.items()})
