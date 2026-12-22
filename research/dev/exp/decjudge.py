"""The decoder as a judge, short: per set and system the IoU of own / fixed / growth / dec / LIGH's plain answer / belief, and belief minus dec with its interval."""
import json
J = json.load(open('<LIGH_BIG>/out/stop_dec.json'))
for k, e in J.items():
    if ':refined' in k: continue
    m = e['mean']; d = e['diff']['belief']; s = e['seeds'].get('dec')
    print(f"{k:24s} own {m['own']:.1f} fixed {m['fixed']:.1f} growth {m['growth']:.1f} dec {m.get('dec', float('nan')):.1f} {[round(x, 1) for x in s] if s else ''} answer {m['answer']:.1f} BELIEF {m['belief']:.1f} | - dec {d['dec'][0]:+.1f} [{d['dec'][1]:+.1f}, {d['dec'][2]:+.1f}] | - answer {d['answer'][0]:+.1f} [{d['answer'][1]:+.1f}, {d['answer'][2]:+.1f}]")
    if 'official' in e: o = e['official']; q = e['official_diff']['belief']['dec']; a = e['official_diff']['belief']['answer']; print(' ' * 24, 'mIoU own %.1f fixed %.1f growth %.1f dec %.1f answer %.1f BELIEF %.1f' % tuple(o[x][1] for x in ('own', 'fixed', 'growth', 'dec', 'answer', 'belief')), '| - dec %+.1f [%+.1f, %+.1f]' % tuple(q[1]), '| - answer %+.1f [%+.1f, %+.1f]' % tuple(a[1]))
