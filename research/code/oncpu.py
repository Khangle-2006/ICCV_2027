"""Runs one of the scoring scripts on the CPU (single precision instead of half), so that the GPU is free for training.   usage: oncpu.py THREADS SCRIPT args...
Every module of our own code is loaded with 'cuda' replaced by 'cpu'; nothing else changes."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import HERE, ROOT, BIG
import sys, os, re; th = int(sys.argv[1]); script = os.path.abspath(sys.argv[2]); os.environ['CUDA_VISIBLE_DEVICES'] = ''; os.environ.setdefault('CPU', '1')
import importlib.abc, importlib.util, torch, cv2; torch.set_num_threads(th); cv2.setNumThreads(1); DIRS = [os.path.dirname(script), HERE]


def port(t):
    t = re.sub(r"torch\.cuda\.set_per_process_memory_fraction\(", "(lambda *a: None)(", t); t = t.replace("torch.autocast('cuda', dtype=torch.float16, enabled=s.half)", "torch.autocast('cpu', enabled=False)").replace("'cuda'", "'cpu'").replace('torch.cuda.empty_cache()', 'None')
    return t.replace('torch.float16', 'torch.float32').replace('.half()', '.float()')


class Finder(importlib.abc.MetaPathFinder, importlib.abc.SourceLoader):
    def find_spec(s, name, path, target=None):
        for d in DIRS:
            f = f'{d}/{name}.py'
            if os.path.exists(f): return importlib.util.spec_from_file_location(name, f, loader=Loader(f))


class Loader(importlib.abc.SourceLoader):
    def __init__(s, f): s.f = f
    def get_filename(s, name): return s.f
    def get_data(s, path): return port(open(path).read()).encode() if path.endswith('.py') else open(path, 'rb').read()
    def path_stats(s, path): raise OSError                                                          # never use or write cached byte code


class OnlyOurs(importlib.abc.MetaPathFinder):
    def find_spec(s, name, path, target=None): return Finder.find_spec(None, name, path) if path is None else None


import runpy; runpy.run_path = lambda p, run_name='<run_path>': exec(compile(port(open(p).read()), p, 'exec'), {'__name__': run_name, '__file__': p})      # rule_one and dec_one start the scorers this way
sys.dont_write_bytecode = True; sys.meta_path.insert(0, OnlyOurs()); sys.argv = sys.argv[2:]; sys.path.insert(0, DIRS[0]); g = {'__name__': '__main__', '__file__': script}; exec(compile(port(open(script).read()), script, 'exec'), g)
