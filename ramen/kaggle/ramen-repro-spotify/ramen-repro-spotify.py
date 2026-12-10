"""
================================================================================
Kaggle GPU reproduction of RaMen (ECAI'25) on the SAME data we use (POG / Spotify)
================================================================================
HOW TO RUN ON KAGGLE:
  1. New Notebook → Settings → Accelerator = GPU (T4 ×2 or P100) and Internet = ON.
  2. Paste this whole file into one cell (or upload as a script) and Run.
  3. It prints RaMen's R@10/N@10/R@20/N@20 for the chosen dataset.
Set DATASET below ("pog" or "spotify"). POG ~15-30 min on T4; Spotify is heavier (~1-2 h).

WHY THIS IS A FAITHFUL, SAME-DATA HEAD-TO-HEAD:
  • Data: xhLiu/BundleConstruction (HF) — RaMen "inherits the features from [28]" (=CLHE=this source);
    counts match RaMen Table 1 exactly (POG 17,449/48,676/20,000; Spotify 118,994/254,155/20,000).
  • Item-item graph (missing from RaMen's repo) is rebuilt per the paper §3.1.3:
    E = Xᵀ·X (X=user-item), edge (i,j) if E_ij ≥ ε, ε=5 (POG) / 450 (Spotify).
  • Hyperparameters per paper §4.1.3: embed 64, batch 1024, lr 1e-3, reg 1e-5,
    N(item-graph layers)=4 for POG, H(hyperedges)=4; trained to the config's epoch count.
================================================================================
"""
import os, subprocess, sys, json
import numpy as np

DATASET = "spotify"        # "pog" or "spotify"
EPS = {"pog": 5, "spotify": 450}[DATASET]
NLAYER_GAT = {"pog": 4, "spotify": 2}[DATASET]     # paper: 4 for POG; 2 for Electronic (Spotify unstated → 2)

def sh(cmd): print("＄", cmd); subprocess.run(cmd, shell=True, check=True)

# ---- 1. deps + repo ----
sh("pip -q install torch_geometric huggingface_hub 2>/dev/null || true")
if not os.path.isdir("RaMen"):
    sh("git clone -q https://github.com/Rec4Fun/RaMen.git")
# tensorboard stub + num_workers (GPU: workers fine, keep as-is) + MPS-safe device already cuda on Kaggle
tp = "RaMen/train.py"
s = open(tp).read()
if "class SummaryWriter" not in s:
    s = s.replace("from torch.utils.tensorboard import SummaryWriter",
                  "class SummaryWriter:\n    def __init__(self,*a,**k): pass\n    def add_scalar(self,*a,**k): pass\n    def close(self,*a,**k): pass")
    open(tp, "w").write(s)

# ---- 2. download OUR data from HF (same source RaMen uses) ----
from huggingface_hub import hf_hub_download
REPO = "xhLiu/BundleConstruction"
dst = f"RaMen/datasets/{DATASET}"; os.makedirs(dst, exist_ok=True)
files = ["count.json", "bi_train.txt", "bi_valid_input.txt", "bi_valid_gt.txt",
         "bi_test_input.txt", "bi_test_gt.txt", "ui_full.txt",
         "content_feature.pt", "description_feature.pt", "item_cf_feature.pt",
         f"{DATASET}_LightGCN_bi_feature.pt"]
for f in files:
    try:
        p = hf_hub_download(REPO, f"{DATASET}/{f}", repo_type="dataset")
        sh(f"cp '{p}' '{dst}/{f}'")
    except Exception as e:
        print(f"  (skip {f}: {e})")

# ---- 3. build the item-item graph per paper §3.1.3 (E=XᵀX, edge if E_ij>=eps), chunked to bound memory ----
import scipy.sparse as sp
n = json.load(open(f"{dst}/count.json"))["#I"]
rows, cols = [], []
for u, line in enumerate(open(f"{dst}/ui_full.txt")):
    parts = line.strip().split(",")
    if len(parts) < 2: continue
    for it in set(int(x) for x in parts[1:]):
        rows.append(u); cols.append(it)
X = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(u + 1, n))
Xc = X.tocsc(); er, ec = [], []
CH = 1000
for st in range(0, n, CH):                       # process items in blocks; threshold per block, never materialize full XᵀX
    sub = (Xc[:, st:st+CH].T @ X).tocoo()         # [ch, n] co-purchase counts
    keep = (sub.data >= EPS) & ((sub.row + st) != sub.col)
    er.append((sub.row[keep] + st).astype(np.int64)); ec.append(sub.col[keep].astype(np.int64))
ei = np.vstack([np.concatenate(er), np.concatenate(ec)]) if er else np.zeros((2, 0), np.int64)
np.save(f"{dst}/iui_edge_index.npy", ei)
print(f"[{DATASET}] iui edges: {ei.shape[1]:,} (eps={EPS})", flush=True)

# ---- 4. run RaMen with the paper's hyperparameters ----
os.chdir("RaMen")
sh(f"python -u train.py -g 0 -d {DATASET} -m RAMEN --wandb 0 "
   f"--iui_path iui_edge_index --n_layer_gat {NLAYER_GAT} --hyper_num 4")
# the run prints 'Best in epoch ..., TOP 10/20: REC_T/NDCG_T' — those are RaMen's R/N @10,@20 on our split.
# clean up large data files so the kernel output download stays small (metrics live in the log)
import glob
for f in glob.glob(f"datasets/{DATASET}/*.pt") + glob.glob(f"datasets/{DATASET}/*.npy"):
    try: os.remove(f)
    except Exception: pass
print("\nDONE. Read the final 'Best in epoch' lines above for RaMen's R@10/N@10/R@20/N@20 on this data.")
