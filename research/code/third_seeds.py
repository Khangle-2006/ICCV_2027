"""The counts in the caption of the third-cue figure (fig_third.py) for every seed of LIGH, not only seed 0: SAM 2.1 Hiera-L on the 400
SpelkeBench images that were not developed on; pokes where its two cues (Q |A|^g) and Eq. 8 (V Q^a |A|^g) pick different masks, the share
where Eq. 8 picks the better one, and the mean change of IoU there. Same files, rule and exponents as fig_third.py; only V changes with
the seed. Everything is read from disk; no network is run, nothing is scored again.
usage: third_seeds.py S DIR COMBO.json OUT.json      DIR: files of prop2.py and pick9.py (sealed/pick)"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import HERE, ROOT, BIG
import sys, os, glob, json, re
S, DIR, CJ, out = sys.argv[1:5]
sys.path.insert(0, HERE); os.environ['SEALED'] = 'open'; os.environ.setdefault('KK_ROOT', S + '/r3work')
import numpy as np, official
def npz(stem, keys):
    F = [np.load(f, allow_pickle=True) for f in sorted(glob.glob(f'{DIR}/{stem}.npz'))]; r = {k: np.concatenate([f[k] for f in F]) for k in keys}; o = r['idx'].argsort(); return {k: v[o] for k, v in r.items()}
E = json.load(open(CJ))['exponents']; gc = E['cheap'][1]; a_, g_ = E['ours'][:2]
P = npz('prop_spelke_all_sam21_l_p*', ('idx', 'U', 'Q', 'A', 'im'))
D_ = official.load(S, 'all'); test = {d[0] for d in official.load(S, 'test')}; fresh = np.array([D_[k][0] in test for k in P['im']])
lg = lambda x: np.log(x[:, :3].astype(float).clip(1e-6, 1))
cheap = (lg(P['Q']) + gc * lg(P['A'])).argmax(1); U = P['U'][:, :3].astype(float); r = np.arange(len(U))
seeds = sorted(int(re.search(r'_s(\d+)\.npz$', f).group(1)) for f in glob.glob(f'{DIR}/value_spelke_all_sam21_l_final_s*.npz'))
R = {}
for s in seeds:
    V = npz(f'value_spelke_all_sam21_l_final_s{s}', ('idx', 'V')); assert np.array_equal(P['idx'], V['idx'])
    ours = (np.log(V['V'][:, :3].astype(float).clip(1e-6)) + a_ * lg(P['Q']) + g_ * lg(P['A'])).argmax(1); dis = fresh & (cheap != ours); du = U[r, ours] - U[r, cheap]
    R[s] = dict(dis=int(dis.sum()), dis_pct=float(100 * dis.sum() / fresh.sum()), better_pct=float(100 * (du[dis] > 0).mean()), dis_mean=float(100 * du[dis].mean()), all_mean=float(100 * du[fresh].mean()))
    print(f'seed {s}: disagree {R[s]["dis"]} ({R[s]["dis_pct"]:.1f} %), Eq. 8 better {R[s]["better_pct"]:.1f} %, mean change there {R[s]["dis_mean"]:+.1f}, over all fresh pokes {R[s]["all_mean"]:+.2f}')
rank = lambda k: int(1 + sum(R[s][k] > R[0][k] for s in seeds))
J = dict(fresh=int(fresh.sum()), seeds=seeds, per_seed=R, exponents=dict(cheap_g=gc, a=a_, g=g_),
         range={k: [min(R[s][k] for s in seeds), max(R[s][k] for s in seeds)] for k in ('dis', 'dis_pct', 'better_pct', 'dis_mean', 'all_mean')},
         rank_seed0={k: rank(k) for k in ('better_pct', 'dis_mean')})
print('ranges', J['range'], 'rank of seed 0 (1 = highest)', J['rank_seed0']); json.dump(J, open(out, 'w'), indent=1)
