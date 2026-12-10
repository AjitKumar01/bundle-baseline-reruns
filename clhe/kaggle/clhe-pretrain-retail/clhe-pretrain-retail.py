"""CLHE on Electronic/Food/Clothing with BLIP text features and the user_item_pretrain purchase-log graph, on a Kaggle GPU.
Protocol as results/clhe_retail: CLHE's four shipped presets on seed 2023, best on validation NDCG@20, then seeds 0, 1.
Inputs: private dataset ajit1729/retail-pretrain-graph. Outputs: /kaggle/working/clhe_pretrain and clhe_pretrain.tgz."""
import glob, json, os, shutil, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
W = '/kaggle/working'; OUT = f'{W}/clhe_pretrain'
def sh(c): print('$', c, flush=True); subprocess.run(c, shell=True, check=True)
sh(f'git clone -q https://github.com/Xiaohao-Liu/CLHE.git {W}/CLHE && cd {W}/CLHE && git checkout -q 74eb236 && git log -1 --format=%H')
tp = f'{W}/CLHE/train.py'; s = open(tp).read()
open(tp, 'w').write(s.replace('from torch.utils.tensorboard import SummaryWriter',
    'class SummaryWriter:\n    def __init__(self,*a,**k): pass\n    def add_scalar(self,*a,**k): pass\n    def close(self,*a,**k): pass'))
up = f'{W}/CLHE/utility.py'; s = open(up).read()
open(up, 'w').write(s.replace('num_workers=10', 'num_workers=0').replace('num_workers=20', 'num_workers=0'))
os.makedirs(f'{W}/CLHE/datasets', exist_ok=True)
tgz = glob.glob('/kaggle/input/**/data.tgz', recursive=True)
if tgz and os.path.isfile(tgz[0]): sh(f'tar xzf {tgz[0]} -C {W}/CLHE/datasets --strip-components=1')
else:
    for c in glob.glob('/kaggle/input/**/count.json', recursive=True):
        d = os.path.dirname(c); shutil.copytree(d, f'{W}/CLHE/datasets/{os.path.basename(d)}', dirs_exist_ok=True)
runner = glob.glob('/kaggle/input/**/clhe_runner.py', recursive=True)[0]
sh(f'ls {W}/CLHE/datasets && nvidia-smi --query-gpu=name --format=csv,noheader')
def run(job):
    d, preset, seed = job
    r = subprocess.run([sys.executable, '-u', runner, '--epochs', '200', '--threads', '2', '--out', OUT, '--dataset', d,
                        '--preset', preset, '--seed', str(seed)], cwd=f'{W}/CLHE', capture_output=True, text=True)
    line = [l for l in r.stdout.splitlines() if ' val R20 ' in l]
    print(line[-1] if line else f'FAILED {job}\n{r.stderr[-1500:]}', flush=True)
DATA = [f'{d}_pretrain_blip' for d in ('electronic', 'food', 'clothing')]
with ThreadPoolExecutor(3) as pool:
    list(pool.map(run, [(d, p, 2023) for d in DATA for p in ('pog_dense', 'pog', 'spotify', 'spotify_sparse')]))
best = {}
for d in DATA:
    rs = [json.load(open(f)) for f in glob.glob(f'{OUT}/{d}/*_seed2023/result.json')]
    best[d] = max(rs, key=lambda r: r['validation'][1])['preset']
print('chosen', best, flush=True)
with ThreadPoolExecutor(3) as pool:
    list(pool.map(run, [(d, best[d], s) for d in DATA for s in (0, 1)]))
json.dump(best, open(f'{OUT}/chosen.json', 'w'))
sh(f'cd {W} && tar czf clhe_pretrain.tgz clhe_pretrain && rm -rf CLHE && echo ALL DONE')
