"""Official RaMen code (ramen_runner_gpu.py) on Electronic/Food/Clothing with BLIP text features and the
user_item_pretrain purchase-log graph, on a Kaggle GPU. Same grid and selection as results/ramen_retail:
lr 1e-3, GAT layers {2, 4}, gamma {.1, .3, .5, .7, .9}, seed 2306, 200 epochs; the best setting on validation
NDCG@20 per dataset, then seeds 0 and 1. Inputs: ajit1729/retail-pretrain-graph. Outputs: /kaggle/working/ramen_pretrain."""
import glob, json, os, shutil, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
W = '/kaggle/working'; OUT = f'{W}/ramen_pretrain'
def sh(c): print('$', c, flush=True); subprocess.run(c, shell=True, check=True)
sh('pip -q install torch_geometric 2>&1 | tail -1 || true')
sh(f'git clone -q https://github.com/Rec4Fun/RaMen.git {W}/RaMen && cd {W}/RaMen && git checkout -q b96038b && git log -1 --format=%H')
tp = f'{W}/RaMen/train.py'; s = open(tp).read()
open(tp, 'w').write(s.replace('from torch.utils.tensorboard import SummaryWriter',
    'class SummaryWriter:\n    def __init__(self,*a,**k): pass\n    def add_scalar(self,*a,**k): pass'))
up = f'{W}/RaMen/utility.py'; s = open(up).read()
open(up, 'w').write(s.replace('num_workers=10', 'num_workers=0').replace('num_workers=20', 'num_workers=0'))
os.makedirs(f'{W}/RaMen/datasets', exist_ok=True)
tgz = glob.glob('/kaggle/input/**/data.tgz', recursive=True)
if tgz and os.path.isfile(tgz[0]): sh(f'tar xzf {tgz[0]} -C {W}/RaMen/datasets --strip-components=1')
else:
    for c in glob.glob('/kaggle/input/**/count.json', recursive=True):
        d = os.path.dirname(c); shutil.copytree(d, f'{W}/RaMen/datasets/{os.path.basename(d)}', dirs_exist_ok=True)
runner = glob.glob('/kaggle/input/**/ramen_runner_gpu.py', recursive=True)[0]
sh(f'ls {W}/RaMen/datasets && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader')
def run(job):
    d, gat, gamma, seed = job
    r = subprocess.run([sys.executable, '-u', runner, '--epochs', '200', '--threads', '2', '--out', OUT, '--dataset', d, '--lr', '1e-3',
                        '--n_layer_gat', str(gat), '--gamma', str(gamma), '--seed', str(seed)], cwd=f'{W}/RaMen', capture_output=True, text=True)
    line = [l for l in r.stdout.splitlines() if ' val R20 ' in l]
    print(line[-1] if line else f'FAILED {job}\n{r.stderr[-1500:]}', flush=True)
DATA = [f'{d}_pretrain_blip' for d in ('electronic', 'food', 'clothing')]
with ThreadPoolExecutor(3) as pool:
    list(pool.map(run, [(d, g, c, 2306) for d in DATA for g in (2, 4) for c in (.1, .3, .5, .7, .9)]))
best = {}
for d in DATA:
    rs = [json.load(open(f)) for f in glob.glob(f'{OUT}/{d}/*_seed2306/result.json')]
    b = max(rs, key=lambda r: r['validation'][1]); best[d] = (b['n_layer_gat'], b['gamma'])
print('chosen', best, flush=True)
with ThreadPoolExecutor(3) as pool:
    list(pool.map(run, [(d, *best[d], s) for d in DATA for s in (0, 1)]))
json.dump(best, open(f'{OUT}/chosen.json', 'w'))
sh(f'cd {W} && tar czf ramen_pretrain.tgz ramen_pretrain && rm -rf RaMen && echo ALL DONE')
