import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch, aug4
torch.cuda.set_per_process_memory_fraction(.2); c = aug4.cells(sys.argv[1], sys.argv[2]); print(sys.argv[2], 'usable anchors', len(c['clip']), 'with motion', int((c['pw'].sum(1) > 0).sum()))
