import sys, os; S = '<WORK>'; os.environ['CUDA_VISIBLE_DEVICES'] = ''; sys.path[:0] = [S + '/r5/code', '<ROUND4>/research']; import re, torch, torch.nn as nn, torch.nn.functional as F, math, gh
src = open(S + '/r5/code/dec9.py').read(); a, b = src.index('class Dec'), src.index('def mask_loss'); ns = dict(nn=nn, torch=torch, F=F, math=math, gh=gh); exec(src[a:b], ns); P = lambda m: sum(p.numel() for p in m.parameters()) / 1e6
for tr, la in ((3, 5), (4, 5), (3, 6), (4, 6)): print('decoder trunk', tr, 'layers', la, round(P(ns['Dec'](3 * 384, 128, tr, la, 3)), 3))
import nets9 as n9
for use in ((1, 1), (0, 1)): h = n9.Reader(clicks=True, use=use, layers=3, content=True, causal=True, jepa=0, latin=False, d=128, trunk=2, din=1152); g = n9.Springs(rho=.01, beta=25., d=128, trunk=2, din=1152); g.trunk = nn.Identity(); cur = P(h.cur); print('reader + springs, shared trunk', round(P(h) + P(g), 3), 'of which the curve network', round(cur, 3))
