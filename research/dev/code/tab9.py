"""Print the final dev numbers of training logs: one look, chosen / best region.   usage: tab9.py LOG..."""
import sys, json
for p in sys.argv[1:]:
    for l in open(p, errors='ignore'):
        if '"spelke_dev"' in l and l.rstrip().endswith('}'):
            n, j = l.split(None, 1); d = json.loads(j); o = [d.get(k) for k in ('spelke_dev', 'coco_dev', 'davis_train')]; print(f'{n:10s} step {d["step"]} {d["sec"]}s value {d["value"]:.4f} regret {d["regret"]:.4f} order {d["order"]:.3f} | ' + '  '.join(f'{100 * x[0]:.1f}/{100 * x[1]:.1f}' for x in o if x) + f'  | mean chosen {100 * sum(x[0] for x in o if x) / 3:.2f}')
