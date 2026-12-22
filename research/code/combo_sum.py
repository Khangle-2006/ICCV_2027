"""Summary of pick_combo.py over systems and sets: what a third opinion adds to the two cues of the segmenter, Q A^g.
usage: combo_sum.py DIR OUT.json [PARTS.json]      PARTS (combo_parts.py): PartImageNet scored on its parts alone, as pre-registered, in place of all its pokes; reads DIR/combo_{MODEL}.json (exponents fixed on the development sets) and DIR/fresh/combo_{MODEL}_fixed.json (exponents taken over, sets and systems never looked at with these rules)"""
import sys, os, json; d, out = sys.argv[1:3]; PARTS = json.load(open(sys.argv[3])) if len(sys.argv) > 3 else {}; N = ('ours', 'oursJ', 'growth', 'dec', 'otsu'); SETS = ('spelke_all', 'fbms_test', 'davis345', 'grabcut', 'berkeley', 'sbd', 'pin_val', 'motion_test', 'cocopan'); R = {}
for m in ('sam_b', 'sam21_l', 'unsamv2', 'sam21_bp', 'unsamv2p'):
    for f, fresh in ((f'{d}/combo_{m}.json', False), (f'{d}/fresh/combo_{m}_fixed.json', True)):
        if not os.path.exists(f): continue
        for st, e in json.load(open(f))['test'].items():
            o = 'official_diff' in e; D = {k: (v[1] if o else v) for k, v in (e['official_diff'] if o else e['diff']).items()}; R[m, st] = dict(fresh=fresh, val={k: (v['official'][1] if o else v['mean']) for k, v in e.items() if isinstance(v, dict) and 'mean' in v}, ar={k: v['official'][0] for k, v in e.items() if isinstance(v, dict) and 'official' in v}, diff=D, ar_diff={k: v[0] for k, v in e['official_diff'].items()} if o else {})
for (m, st), v in R.items():
    if st == 'pin_val' and m in PARTS: v.update(val=PARTS[m]['part']['val'], diff=PARTS[m]['part']['diff'], parts_only=True)
J = {f'{m}|{st}': v for (m, st), v in R.items()}; S = {}
for name, pick in (('all', lambda k, v: True), ('fresh', lambda k, v: v['fresh']), ('first', lambda k, v: not v['fresh']), ('nococo', lambda k, v: k[1] != 'cocopan'), ('fresh_nococo', lambda k, v: v['fresh'] and k[1] != 'cocopan'), ('people', lambda k, v: k[1] not in ('cocopan', 'motion_test'))):
    c = {k: v for k, v in R.items() if pick(k, v)}; S[name] = dict(cells=len(c))
    for n in N:
        x = [v['diff'][f'{n} combined - cheap'] for v in c.values() if f'{n} combined - cheap' in v['diff']]
        if not x: x = [[v['val'][f'{n} combined'] - v['val']['cheap']] for v in c.values() if f'{n} combined' in v['val']]
        if x: S[name][n] = dict(mean=sum(t[0] for t in x) / len(x), pos=sum(t[0] > 0 for t in x), clear=sum(len(t) > 1 and t[1] > 0 for t in x), harm=sum(len(t) > 1 and t[2] < 0 for t in x), n=len(x), low=min(t[0] for t in x), high=max(t[0] for t in x))
    for a, b in (('ours combined', 'otsu combined'), ('ours combined', 'growth combined'), ('ours combined', 'dec combined'), ('ours combined', 'oursJ combined'), ('ours combined', 'own')):
        x = [v['diff'][f'{a} - {b}'] for v in c.values() if f'{a} - {b}' in v['diff']]; S[name][f'{a} - {b}'] = dict(mean=sum(t[0] for t in x) / max(len(x), 1), pos=sum(t[0] > 0 for t in x), clear=sum(t[1] > 0 for t in x), harm=sum(t[2] < 0 for t in x), n=len(x))
json.dump(dict(cells=J, summary=S), open(out, 'w'), indent=1)
for st in SETS: print(f'{st:12s}', ' | '.join(f'{m} {R[m, st]["val"]["cheap"]:.1f} ours {R[m, st]["diff"]["ours combined - cheap"][0]:+.1f} growth {R[m, st]["diff"]["growth combined - cheap"][0]:+.1f} dec {R[m, st]["diff"]["dec combined - cheap"][0]:+.1f}' + ('*' if R[m, st]['fresh'] else '') for m in ('sam_b', 'sam21_l', 'unsamv2', 'sam21_bp', 'unsamv2p') if (m, st) in R))
for k, v in S.items(): print(k, v['cells'], {a: (round(b['mean'], 2), f"{b['pos']}/{b['n']} up, {b['clear']} clear, {b['harm']} harm") for a, b in v.items() if a != 'cells'})
