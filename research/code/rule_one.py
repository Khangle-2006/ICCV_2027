"""The same pipeline without any learned part: untrained springs, the region is every token that follows more than c (c tuned on the dev sets), the look is the closest
one in which that region is not cut by the window; same pixel growth, same clicks. Further answers use further thresholds. Runs the scoring scripts unchanged.
usage: rule_one.py S READER SET c1,c2,c3 [part nparts]     READER: a checkpoint with untrained springs (fix=1); SET: as in score9.py, spelke_off, or click:SET"""
import sys, os, runpy; S, rd, st, cs = sys.argv[1:5]; CS = [float(v) for v in cs.split(',')]; part, np_ = (sys.argv[5], sys.argv[6]) if len(sys.argv) > 6 else ('0', '1'); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); os.environ.setdefault('KK_ROOT', S + '/r3work'); import torch, engine9 as e9; dev = 'cuda'; Base = e9.Model


class RuleModel(Base):
    def picks(s, st_, rd_):
        """(look, stop) for every threshold -> list of B x 2"""
        out = []; ok = torch.stack([torch.from_numpy(l['ok']).to(dev) for l in st_['L']], 1)
        for c in CS:
            best = torch.zeros(st_['B'], 2, dtype=torch.long, device=dev); done = torch.zeros(st_['B'], dtype=torch.bool, device=dev)
            for i in reversed(range(len(rd_))):
                r = rd_[i]; n = (r['R'] > c).sum(-1).clamp_min(1); k = (r['ks'].float().log()[None] - n.float().log()[:, None]).abs().argmin(-1); cut = r['w'][torch.arange(len(k)), k, -1] > 0; t = ok[:, i] & (~cut if i else torch.ones_like(cut)) & ~done; best[t] = torch.stack([torch.full_like(k, i), k], 1)[t]; done |= t
            out.append(best)
        return out

    @torch.no_grad()
    def values(s, st_, rd_, seen=None):
        K = rd_[0]['q'].shape[-1]; v = torch.full((st_['B'], len(rd_), K), -1e4, device=dev); p = s.picks(st_, rd_)[0]; v[torch.arange(st_['B']), p[:, 0], p[:, 1]] = 0.; return v, torch.stack([r['ks'] for r in rd_]), None

    @torch.no_grad()
    def several(s, st_, size, m=3, token=False, **k):
        rd_ = s.read(st_); p = s.picks(st_, rd_); out = []
        for j in range(m): q = p[min(j, len(p) - 1)]; pot, W = s.pixels(st_, rd_, q[:, 0], q[:, 1], token); out.append(s.to_frame(pot, W, *size))
        return torch.stack(out), s.values(st_, rd_)[0]


e9.Model = RuleModel; os.environ.setdefault('TAG', 'rule')
if st == 'spelke_off': sys.argv = [os.path.dirname(os.path.abspath(__file__)) + '/official.py', S, rd, 'none', os.environ.get('WHICH', 'dev'), part, np_]
elif st.startswith('click:'): sys.argv = [os.path.dirname(os.path.abspath(__file__)) + '/noc.py', S, rd, 'none', st[6:], os.environ.get('NC', '20'), os.environ.get('MAX', '1500' if st == 'click:sbd' else '1000000000'), part, np_]
else: sys.argv = [os.path.dirname(os.path.abspath(__file__)) + '/score9.py', S, rd, 'none', st, part, np_]
runpy.run_path(sys.argv[0], run_name='__main__')
