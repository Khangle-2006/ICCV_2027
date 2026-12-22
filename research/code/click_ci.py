"""Differences between the click rules on the development sets, with intervals (pokes resampled; 2,000 draws)."""
import json, sys, numpy as np
S=sys.argv[1]+'/r5/exp/'
Z={d:np.load(S+f'clickwrong_{d}_final_s0_tok.npz',allow_pickle=True) for d in ('spelke_dev','coco_dev','davis_train')}
R=np.random.default_rng(0); res={}
for rule in ('side','side_.3','far','last'):
    out=[]
    for d,z in Z.items():
        D=z[rule]-z['now']; n=len(D); r=R.integers(n,size=(2000,n)); m=D[r].mean(1); out.append(m)
        res[f'{rule}/{d}']=dict(gain=(100*D.mean(0)).round(2).tolist(), lo=(100*np.percentile(m,2.5,0)).round(2).tolist(), hi=(100*np.percentile(m,97.5,0)).round(2).tolist())
        print(f'{rule:8s}{d:12s}',' '.join(f'c{k+1}:{100*D[:,k].mean():+.1f}[{100*np.percentile(m[:,k],2.5):+.1f},{100*np.percentile(m[:,k],97.5):+.1f}]' for k in (1,2,3,4,6,9)))
    M=np.mean(out,0); mean=np.mean([(z[rule]-z['now']).mean(0) for z in Z.values()],0)
    res[rule]=dict(gain=(100*mean).round(2).tolist(), lo=(100*np.percentile(M,2.5,0)).round(2).tolist(), hi=(100*np.percentile(M,97.5,0)).round(2).tolist())
    print(f'{rule:8s}MEAN        ',' '.join(f'c{k+1}:{100*mean[k]:+.1f}[{100*np.percentile(M[:,k],2.5):+.1f},{100*np.percentile(M[:,k],97.5):+.1f}]' for k in range(1,10)))
for rule in ('now','side','side_.3'): print(rule,'mean of three sets',np.round(100*np.mean([z[rule].mean(0) for z in Z.values()],0),1))
def noc(a,t): k=(a>=t); return np.where(k.any(1),k.argmax(1)+1,10)
for rule in ('now','side','side_.3'): print(rule,'clicks to .80/.85/.90, mean of three sets',[round(float(np.mean([noc(z[rule],t).mean() for z in Z.values()])),2) for t in (.8,.85,.9)])
json.dump(res,open(S+'click_ci.json','w'),indent=1)
