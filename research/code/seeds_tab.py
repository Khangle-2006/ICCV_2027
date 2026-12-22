"""Table of LIGH over all seeds of the locked recipe (appendix): one answer per poke, seed by seed, and our stop as the chooser of other systems' masks.
usage: seeds_tab.py SEEDS.json COMBO.json OUT.tex [vi]      SEEDS.json: seeds10.py; COMBO.json: seeds10_combo.py (left out if missing)"""
import sys, os, re, json; f1, f2, out = sys.argv[1:4]; VI = sys.argv[4:5] == ['vi']; AREA = (lambda t: t) if VI else (lambda t: re.sub(r'(?<![|\\])A\^', '|A|^', t).replace('$A$: area', '$|A|$: area')); dot = (lambda s: s.replace('.', '{,}').replace('-', '$-$')) if VI else (lambda s: s.replace('-', '$-$'))   # decimal comma in Vietnamese; a minus sign, not a hyphen
J = json.load(open(f1)); C = json.load(open(f2)) if os.path.exists(f2) else None; n = len(J['seeds']); SETS = ('fbms_test', 'motion_test', 'davis345')
fmt = lambda x, p='': dot(f'{x:{p}.1f}'); iv = lambda lo, hi: '{\\tiny[' + fmt(lo) + (';\\,' if VI else ',\\,') + fmt(hi) + ']}'
L = ['\\begin{table}[h]' if VI else '\\begin{table*}[t]', '\\centering\\footnotesize\\setlength{\\tabcolsep}{3pt}', '\\begin{tabular}{@{}lccccc@{}}', '\\toprule',
     (' & SpelkeBench AR & mIoU & FBMS & chuyển động giữ kín & DAVIS-345 \\\\' if VI else ' & SpelkeBench AR & mIoU & FBMS & held-out motion & DAVIS-345 \\\\'), '\\midrule']
for i, s in enumerate(J['seeds']):
    row = [J['spelke']['ar']['per_seed'][i], J['spelke']['miou']['per_seed'][i]] + [J['other'][st]['per_seed'][i] for st in SETS]
    L.append((f'hạt {s}' if VI else f'seed {s}') + (' (bảng chính)' if VI and s < 3 else ' (main tables)' if s < 3 and not VI else '') + ' & ' + ' & '.join(fmt(x) for x in row) + ' \\\\')
L.append('\\midrule')
allv = [J['spelke']['ar'], J['spelke']['miou']] + [J['other'][st] for st in SETS]
L.append((f'trung bình {n} hạt' if VI else f'mean of {n}') + ' & ' + ' & '.join(fmt(e['mean']) + '\\,' + iv(e['lo'], e['hi']) for e in allv) + ' \\\\')
L.append(('độ lệch giữa các hạt' if VI else 'deviation over seeds') + ' & ' + ' & '.join(fmt(e['sd']) for e in allv) + ' \\\\')
L.append(('thấp nhất / cao nhất' if VI else 'lowest / highest') + ' & ' + ' & '.join(fmt(e['min']) + ' / ' + fmt(e['max']) for e in allv) + ' \\\\')
if C:
    L += ['\\midrule', '\\multicolumn{6}{@{}l}{\\emph{' + ('LIGH chọn mặt nạ cho hệ khác: $V\\,Q^a A^{\\gamma}$ trừ $Q\\,A^{\\gamma}$, trung bình các hạt, hạt thấp nhất' if VI else 'our stop choosing another system\'s masks: $V\\,Q^a A^{\\gamma}$ minus $Q\\,A^{\\gamma}$, mean over seeds, lowest seed') + '}} \\\\']
    for m, nm in (('sam_b', 'SAM ViT-B'), ('sam21_l', 'SAM\\,2.1 Hiera-L'), ('unsamv2', 'UnSAMv2')):
        e = [C.get(f'{m}|{st}', {}).get('ours combined - cheap') for st in ('spelke_all',) + SETS]
        if not all(e): continue
        L.append(nm + ' & & ' + ' & '.join(fmt(x['mean'], '+') + '\\,' + iv(x['lo'], x['hi']) + ', ' + fmt(x['min'], '+') for x in e) + ' \\\\')
L += ['\\bottomrule', '\\end{tabular}']
if VI: L += [f'\\caption{{\\textbf{{LIGH qua {n} hạt giống của cùng công thức.}} Hạt 0--2 là của các bảng chính; hạt 3--9 được huấn luyện sau khi đã chấm bộ kiểm tra với ba hạt đầu, không đổi gì. Mọi hạt chấm cùng một cách, từ các chuỗi đã lưu của mã đóng băng (có thể lệch bảng chính ở chữ số cuối). Khoảng tin cậy 95\\,\\%: lấy mẫu lại cả hạt giống lẫn ảnh (FBMS, clip giữ kín, DAVIS: clip). Khối dưới: SpelkeBench tính bằng mIoU chính thức, số mũ giữ nguyên như ở Bảng~\\ref{{tab:bathu}}.}}', '\\label{tab:muoihat}', '\\end{table}']
else: L += [f'\\caption{{\\textbf{{\\ours{{}} over {n} seeds of the same recipe.}} Seeds 0--2 are those of the main tables; seeds 3--9 were trained after the test sets had been scored with the first three, with nothing changed. All seeds are scored the same way, from the stored chains of the frozen code (which can differ from \\cref{{tab:spelke}} in the last digit). 95\\,\\% intervals resample seeds and images together (FBMS, held-out motion, DAVIS: clips). Lower block: SpelkeBench in official mIoU; exponents as in \\cref{{tab:third}}, unchanged.}}', '\\label{tab:seeds}', '\\end{table*}']
open(out, 'w').write(AREA('\n'.join(L) + '\n')); print('\n'.join(L[4:]))
