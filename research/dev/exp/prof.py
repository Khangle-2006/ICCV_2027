import sys, cProfile, pstats, io, runpy; a = sys.argv[1:]; sys.argv = a; p = cProfile.Profile(); p.enable()
try: runpy.run_path(a[0], run_name='__main__')
finally: p.disable(); s = io.StringIO(); pstats.Stats(p, stream=s).sort_stats('tottime').print_stats(14); print('\n'.join(l[:150] for l in s.getvalue().splitlines()[4:24]))
