"""RaMen, paper version (ramen_paper.py), with BLIP text features (ajit1729/clhe-retail-blip), on a Kaggle GPU.
Inputs: private dataset ajit1729/ramen-retail-splits (data.tgz in RaMen's format + the four scripts).
Outputs: /kaggle/working/ramen_paper (one result.json per run) and ramen_paper.tgz."""
import glob, os, shutil, subprocess, sys
W = '/kaggle/working'
def sh(c): print('$', c, flush=True); subprocess.run(c, shell=True, check=True)
sh('pip -q install torch_geometric 2>&1 | tail -1 || true')
if not os.path.isdir(f'{W}/RaMen'):
    sh(f'git clone -q https://github.com/Rec4Fun/RaMen.git {W}/RaMen && cd {W}/RaMen && git checkout -q b96038b && git log -1 --format=%H')
tp = f'{W}/RaMen/train.py'; s = open(tp).read()
if 'class SummaryWriter' not in s:   # tensorboard is only used for logging
    open(tp, 'w').write(s.replace('from torch.utils.tensorboard import SummaryWriter',
        'class SummaryWriter:\n    def __init__(self,*a,**k): pass\n    def add_scalar(self,*a,**k): pass'))
up = f'{W}/RaMen/utility.py'; s = open(up).read()
open(up, 'w').write(s.replace('num_workers=10', 'num_workers=0').replace('num_workers=20', 'num_workers=0'))
os.makedirs(f'{W}/RaMen/datasets', exist_ok=True)
tgz = [p for p in glob.glob('/kaggle/input/**/data.tgz', recursive=True) if 'blip' in p]
if tgz and os.path.isfile(tgz[0]):
    sh(f'tar xzf {tgz[0]} -C {W}/RaMen/datasets --strip-components=1')
else:   # Kaggle unpacked the archive itself
    for c in glob.glob('/kaggle/input/**/count.json', recursive=True):
        d = os.path.dirname(c); shutil.copytree(d, f'{W}/RaMen/datasets/{os.path.basename(d)}', dirs_exist_ok=True)
sh(f'ls {W}/RaMen/datasets')
os.makedirs(f'{W}/code', exist_ok=True)
for f in ('ramen_paper.py', 'ramen_paper_runner.py', 'ramen_runner.py', 'ramen_paper_search.py'):
    shutil.copy(glob.glob(f'/kaggle/input/**/{f}', recursive=True)[0], f'{W}/code/{f}')
sh('nvidia-smi --query-gpu=name,memory.total --format=csv')
for d in ('electronic_clean_blip', 'food_clean_blip', 'clothing_clean_blip'):
    sh(f'cd {W}/RaMen && python {W}/code/ramen_paper_runner.py --dataset {d} --L1 2 --L2 2 --N 2 --Z 2 --H 8 '
       f'--beta .5 --gamma .5 --lambda1 .5 --check 2>&1 | tail -1')
env = dict(os.environ, RAMEN_REPO=f'{W}/RaMen', RAMEN_PYTHON=sys.executable, RAMEN_OUT=f'{W}/ramen_paper')
subprocess.run([sys.executable, '-u', f'{W}/code/ramen_paper_search.py', '--trials', '24', '--parallel', '3', '--variant', 'clean_blip', '--no-diagnostic'], env=env, check=True)
sh(f'cd {W} && tar czf ramen_paper.tgz ramen_paper && rm -rf RaMen && echo ALL DONE')
