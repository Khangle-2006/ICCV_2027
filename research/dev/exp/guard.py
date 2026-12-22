"""Memory guard for my own jobs.   guard.py S LOW_GB HOURS
When less than LOW_GB are available in two looks three seconds apart, the least important of MY exploratory programs is stopped, so that neither the services of the account nor the scoring runs are hit.
Only processes of this user whose arguments hold the full path of one of the scripts below (and the word next to it) are ever touched. Ends after the first stop, so that I am told, or after HOURS."""
import os, sys, time, signal; S, LOW, HOURS = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]); C = S + '/r5/code/'
ORDER = [(C + 'askknown.py', None), (C + 'clickwrong.py', None), (C + 'score9.py', 'cocopan_dev'), (C + 'ceil9.py', None), (C + 'find_teaser.py', None), (C + 'member9.py', None), (C + 'dec_ask.py', None), (C + 'samask.py', 'coco_dev'), (C + 'samask.py', 'davis_train')]


def avail(): return next(int(l.split()[1]) / 1048576 for l in open('/proc/meminfo') if l.startswith('MemAvailable'))


def mine(script, word):
    o = []
    for p in filter(str.isdigit, os.listdir('/proc')):
        try:
            if os.stat('/proc/' + p).st_uid != os.getuid(): continue
            a = open(f'/proc/{p}/cmdline', 'rb').read().decode(errors='ignore').split('\0')
            if script in a and (word is None or word in a) and 'python' in a[0] : o.append(int(p))
        except (FileNotFoundError, ProcessLookupError, PermissionError): pass
    return o


if HOURS == 0: print('available', round(avail(), 1), 'GB;', {os.path.basename(s): mine(s, w) for s, w in ORDER}); sys.exit()
end, low = time.time() + 3600 * HOURS, 0
while time.time() < end and not os.path.exists(S + '/r5/exp/guard.stop'):
    low = low + 1 if avail() < LOW else 0
    if low >= 2:
        for s, w in ORDER:
            p = mine(s, w)
            if p: [os.kill(q, signal.SIGTERM) for q in p]; time.sleep(8); [os.kill(q, signal.SIGKILL) for q in p if q in mine(s, w)]; time.sleep(5); print(time.strftime('%H:%M:%S'), 'stopped', os.path.basename(s), p, '| now available', round(avail(), 1), 'GB', flush=True); sys.exit(3)
        print(time.strftime('%H:%M:%S'), 'memory low and nothing of mine that may be stopped', round(avail(), 1), 'GB', flush=True); sys.exit(4)
    time.sleep(3)
print(time.strftime('%H:%M:%S'), 'guard ends', flush=True)
