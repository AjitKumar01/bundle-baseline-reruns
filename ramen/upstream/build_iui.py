"""Build RaMen's item-item graph (missing from the repo) per the paper §3.1.3:
E = X^T X  (X = user-item binary matrix from ui_full.txt), edge (i,j) if E_ij >= eps, i != j.
eps = 5 (POG), 450 (Spotify), 1 (Electronic/Food). Saves datasets/<ds>/iui_edge_index.npy as [2, num_edges].
Run: DS=pog EPS=5 python build_iui.py
"""
import os, json, numpy as np, scipy.sparse as sp

DS = os.environ.get("DS", "pog")
EPS = int(os.environ.get("EPS", "5"))
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "datasets", DS)
n = json.load(open(os.path.join(ROOT, "count.json")))["#I"]

rows, cols = [], []
for u, line in enumerate(open(os.path.join(ROOT, "ui_full.txt"))):
    parts = line.strip().split(",")
    if len(parts) < 2:
        continue
    items = set(int(x) for x in parts[1:])        # unique items per user (binary interaction)
    for it in items:
        rows.append(u); cols.append(it)
U = u + 1
X = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(U, n))
E = (X.T @ X).tocoo()                              # item co-purchase counts
mask = (E.data >= EPS) & (E.row != E.col)
ei = np.vstack([E.row[mask], E.col[mask]]).astype(np.int64)   # [2, num_edges], symmetric
np.save(os.path.join(ROOT, "iui_edge_index.npy"), ei)
deg = np.bincount(ei[0], minlength=n)
print(f"{DS}: eps={EPS} | users {U} items {n} | iui edges {ei.shape[1]:,} | "
      f"items with >=1 edge {int((deg>0).sum()):,} ({100*(deg>0).mean():.0f}%) | avg deg {deg.mean():.1f}")
