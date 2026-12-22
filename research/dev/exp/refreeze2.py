"""Puts newer versions of files, or new files, into one of the frozen copies and prints the old and the new code id.   refreeze2.py S FOLDER FILE..."""
import sys, os, hashlib, shutil; S, K = sys.argv[1:3]; h = lambda f: hashlib.sha256(open(f, 'rb').read()).hexdigest(); old_id = h(K + '/SHA256')[:12]; os.chmod(K, 0o750); os.chmod(K + '/SHA256', 0o640)
for f in sys.argv[3:]:
    L = [l for l in open(K + '/SHA256').read().splitlines() if l.split()[-1].split('/')[-1] != f]; new = not os.path.exists(f'{K}/{f}')
    if not new: os.chmod(f'{K}/{f}', 0o640)
    shutil.copyfile(f'{S}/r5/code/{f}', f'{K}/{f}.new'); os.replace(f'{K}/{f}.new', f'{K}/{f}'); os.chmod(f'{K}/{f}', 0o440); L.append(f'{h(K + "/" + f)}  {f}'); open(K + '/SHA256', 'w').write('\n'.join(sorted(L, key=lambda l: l.split()[-1])) + '\n'); print(f, 'new' if new else 'replaced')
os.chmod(K + '/SHA256', 0o440); os.chmod(K, 0o550); print('code id', old_id, '->', h(K + '/SHA256')[:12])
