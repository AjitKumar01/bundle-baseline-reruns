"""DDBC (Tu et al., ICLR 2026) rerun with its released checkpoints (huggingface.co/liaialley/DDBC) and data, on our
DDBC-protocol queries, on a Kaggle GPU. flash_attn (Ampere+ only) and the unused Mamba packages are replaced by the
stand-ins in stubs/. Outputs /kaggle/working/ddbc_out/<case>.npz (see ddbc_dump.py)."""
import glob, os, shutil, subprocess, sys
W = '/kaggle/working'; WS = '/workspace'; OUT = f'{W}/ddbc_out'
def sh(c): print('$', c, flush=True); subprocess.run(c, shell=True, check=True)
inp = os.path.dirname(glob.glob('/kaggle/input/**/ddbc_dump.py', recursive=True)[0])
sh('pip -q install lightning==2.2.1 hydra-core==1.3.2 omegaconf==2.3.0 einops timm datasets faiss-cpu rich torchmetrics wandb 2>&1 | tail -2 || true')
sh(f'git clone -q https://github.com/LiAi16/DDBC.git /tmp/ddbc && cd /tmp/ddbc && git checkout -q e1f4afc && git log -1 --format=%H')
os.makedirs(WS, exist_ok=True); sh(f'cp -r /tmp/ddbc/. {WS}/ && cp {inp}/ddbc_dump.py {WS}/')
archive = glob.glob('/kaggle/input/**/ddbc.bin', recursive=True)
if archive: sh(f'cd /tmp && unzip -o -q {archive[0]} "datasets/*" -x "__MACOSX/*" && cp -r /tmp/datasets/pog_dense /tmp/datasets/spotify {WS}/')
else:
    for d in ('pog_dense', 'spotify'): shutil.copytree(glob.glob(f'/kaggle/input/**/datasets/{d}', recursive=True)[0], f'{WS}/{d}', dirs_exist_ok=True)
from huggingface_hub import hf_hub_download
for f in ('pog_dense.ckpt', 'spotify30.ckpt', 'spotify60.ckpt', 'spotify90.ckpt'):
    shutil.copy(hf_hub_download('liaialley/DDBC', f), f'{WS}/{f}')
sh('nvidia-smi --query-gpu=name,memory.total --format=csv,noheader')
os.makedirs(OUT, exist_ok=True)
CASES = ('pog_dense_k4',)  # version 3: POG only (versions 1-2 ran all four; Spotify results came from version 2)
# DDBC targets PyTorch 2.2, where torch.load unpickles fully by default; newer PyTorch defaults to weights_only=True,
# which refuses its Lightning checkpoints. Restore the 2.2 default inside this sandbox only.
env = dict(os.environ, PYTHONPATH=f'{inp}/stubs:{WS}', HYDRA_FULL_ERROR='1', WANDB_MODE='disabled', TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD='1')
for case, k in [c for c in (('pog_dense_k4', 4), ('spotify_k30', 30), ('spotify_k60', 60), ('spotify_k90', 90)) if c[0] in CASES]:
    name = case.split('_k')[0]
    shutil.copy(f'{inp}/cases/{case}/test.txt', f'{WS}/{name}/test.txt')   # our queries, in our order
    r = subprocess.run([sys.executable, '-u', 'ddbc_dump.py', case, str(k), f'{OUT}/{case}.npz'], cwd=WS, env=env, capture_output=True, text=True)
    print(r.stdout[-3000:], flush=True)
    if r.returncode: print('FAILED', case, r.stderr[-6000:], flush=True)
sh(f'cd {W} && ls -la ddbc_out && echo ALL DONE')
