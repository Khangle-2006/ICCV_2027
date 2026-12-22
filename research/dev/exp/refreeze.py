"""Puts newer versions of some files into the frozen copy of the scoring code and prints the old and the new code id.   refreeze.py S FILE..."""
import sys, os, hashlib, shutil; S = sys.argv[1]; K = '<LIGH_BIG>/sealed_code'; h = lambda f: hashlib.sha256(open(f, 'rb').read()).hexdigest(); old_id = h(K + '/SHA256')[:12]
for f in sys.argv[2:]:
    m = open(K + '/SHA256').read(); old = h(f'{K}/{f}'); assert m.count(old) == 1, f; os.chmod(K, 0o750); os.chmod(f'{K}/{f}', 0o640); os.chmod(K + '/SHA256', 0o640)
    tmp = f'{K}/{f}.new'; shutil.copyfile(f'{S}/r5/code/{f}', tmp); os.replace(tmp, f'{K}/{f}'); open(K + '/SHA256', 'w').write(m.replace(old, h(f'{K}/{f}'))); [os.chmod(f'{K}/{q}', 0o440) for q in (f, 'SHA256')]; os.chmod(K, 0o550)
print('code id', old_id, '->', h(K + '/SHA256')[:12], 'files', sys.argv[2:])
