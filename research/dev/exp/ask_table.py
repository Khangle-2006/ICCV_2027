"""prints all questions and the paired differences that the collector knows.   ask_table.py S"""
import sys; S=sys.argv[1]; D={}
for l in open(S+'/r5/exp/so_lieu_now.txt'):
    p=l.split()
    if len(p)>=2 and (p[0].startswith('ask.') or p[0].startswith('diffask.')): D[p[0]]=p[1]
for st in ('spelke','motion_test','davis345'):
    print('==',st)
    for w in ('cut','mid','half','random','user','set'): print(f'  {w:7s}',' '.join(D.get(f'ask.{st}.ours.{w}.{i}','-') for i in range(4)))
    for w in ('mid','half','random','set'):
        for n in (1,3):
            k=f'diffask.{st}.{w}.{n}.'
            if k+'mean' in D: print(f'    ours - {w} after {n}: {D[k+"mean"]} [{D[k+"lo"]}, {D[k+"hi"]}]')
