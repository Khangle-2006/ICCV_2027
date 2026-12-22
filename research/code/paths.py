"""Where things are. LIGH_BIG: a folder on a large disk with weights/ (frozen backbones), dl/ (downloaded test sets), data/ (motion labels of further clips), out/ (checkpoints), log/."""
import os
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE)); BIG = os.environ.get('LIGH_BIG', os.path.join(HERE, 'big'))
