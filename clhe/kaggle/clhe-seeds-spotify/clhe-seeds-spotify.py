"""Kaggle GPU: CLHE (WSDM'24) with its own code and shipped settings, three seeds, per-query test metrics.

Data: xhLiu/BundleConstruction on Hugging Face, the source CLHE and RaMen use. The SHA-256 of every split file is
printed so it can be checked against our local copies. Settings: CLHE's run.sh preset and config.yaml for the dataset.
The epoch is chosen per seed on validation as in CLHE's train.py (both Recall@20 and NDCG@20 must improve); test is
scored once at that epoch. Output: /kaggle/working/clhe_out/<dataset>/seed<s>.json with per-query [bundle id,
Recall@20, NDCG@20]. Settings: Accelerator GPU, Internet on. DATASET is set per kernel.
"""
import copy, hashlib, json, os, shutil, subprocess, sys, time
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"  # the 16 GB T4 OOMed at step 1 through fragmentation
DATASET = "spotify"
SEEDS = [2023, 0, 1]
PRESETS = {  # CLHE run.sh
    "pog_dense": dict(item_augment="MD", bundle_augment="ID", bundle_ratio=.5, bundle_cl_temp=.05, bundle_cl_alpha=2, cl_temp=.5, cl_alpha=.1),
    "pog": dict(item_augment="FN", bundle_augment="ID", bundle_ratio=.5, bundle_cl_temp=.01, bundle_cl_alpha=.5, cl_temp=.5, cl_alpha=2),
    "spotify": dict(item_augment="MD", bundle_augment="ID", bundle_ratio=.05, bundle_cl_temp=.2, bundle_cl_alpha=.5, cl_temp=.05, cl_alpha=.1),
    "spotify_sparse": dict(item_augment="MD", bundle_augment="ID", bundle_ratio=.05, bundle_cl_temp=1, bundle_cl_alpha=1, cl_temp=.2, cl_alpha=.1)}
CONFIG = {  # CLHE config.yaml
    "pog": dict(batch_size_train=256, batch_size_test=1024, epochs=50),
    "pog_dense": dict(batch_size_train=256, batch_size_test=1024, epochs=50),
    "spotify": dict(batch_size_train=128, batch_size_test=128, epochs=100),  # preset 256/256 OOMs on the 16 GB T4; the only deviation
    "spotify_sparse": dict(batch_size_train=256, batch_size_test=256, epochs=100)}


def sh(c):
    print("$", c, flush=True); subprocess.run(c, shell=True, check=True)


sh("pip -q install huggingface_hub pyyaml tensorboard tensorboardX 2>/dev/null || true")
sh("rm -rf CLHE && git clone -q https://github.com/Xiaohao-Liu/CLHE.git")
os.chdir("CLHE"); sys.path.insert(0, os.getcwd())
os.makedirs(f"datasets/{DATASET}", exist_ok=True)
from huggingface_hub import list_repo_files, hf_hub_download
REPO = "xhLiu/BundleConstruction"
for f in list_repo_files(REPO, repo_type="dataset"):
    if f.startswith(DATASET + "/") and not f.endswith("/"):
        shutil.copy(hf_hub_download(REPO, f, repo_type="dataset"), f"datasets/{DATASET}/{os.path.basename(f)}")
hashes = {f: hashlib.sha256(open(f"datasets/{DATASET}/{f}", "rb").read()).hexdigest()
          for f in sorted(os.listdir(f"datasets/{DATASET}")) if f.startswith("bi_")}
print("SPLIT SHA256", json.dumps(hashes), flush=True)

import numpy as np, torch
import models
from utility import Datasets
from train import setup_seed
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def per_query(model, loader, k=20):
    model.eval(); out = []; rs = model.propagate()
    disc = 1 / torch.log2(torch.arange(2, k + 2, dtype=torch.float, device=device))
    with torch.no_grad():
        for index, b_i_input, seq, gt in loader:
            b_i_input, seq, gt = b_i_input.to(device), seq.to(device), gt.to(device)
            pred = model.evaluate(rs, (index.to(device), b_i_input, seq)) - 1e8 * b_i_input
            hit = gt.gather(1, pred.topk(k).indices); pos = gt.sum(1)
            idcg = torch.stack([disc[:int(min(p, k))].sum() for p in pos])
            r = torch.stack([hit.sum(1) / pos, (hit * disc).sum(1) / idcg], 1).cpu()
            out += [[int(i), float(a), float(b)] for i, (a, b) in zip(index.tolist(), r.tolist())]
    return out


os.makedirs(f"/kaggle/working/clhe_out/{DATASET}", exist_ok=True)
json.dump(hashes, open(f"/kaggle/working/clhe_out/{DATASET}/split_sha256.json", "w"))
for seed in SEEDS:
    conf = dict(data_path="./datasets/", topk=[20], neg_num=1, embedding_sizes=[64], num_layerss=[1], lrs=[1e-3], l2_regs=[1e-5],
                test_interval=1, **CONFIG[DATASET], **PRESETS[DATASET], gpu="0", dataset=DATASET, model="CLHE", info="", lr=1e-3, reg=1e-5,
                dropout_rate=.2, noise_weight=.02, attention="", trans_layer=1, num_token=200, seed=seed, epoch=-1, device=device)
    setup_seed(seed); ds = Datasets(conf)
    conf.update(num_users=ds.num_users, num_bundles=ds.num_bundles, num_items=ds.num_items, l2_reg=1e-5, embedding_size=64, num_layers=1)
    model = models.CLHE(conf, ds.graphs, ds.features).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    setup_seed(seed); best = (0, 0); state = None; history = []; start = time.time()
    for epoch in range(conf["epochs"]):
        model.train(True)
        for batch in ds.train_loader:
            opt.zero_grad(); model([x.to(device) for x in batch])["loss"].backward(); opt.step()
        val = np.asarray([q[1:] for q in per_query(model, ds.val_loader)]).mean(0); history.append(val.tolist())
        print(f"seed {seed} epoch {epoch} val R20 {val[0]:.4f} N20 {val[1]:.4f} {time.time()-start:.0f}s", flush=True)
        if val[0] > best[0] and val[1] > best[1]:
            best = (float(val[0]), float(val[1])); state = copy.deepcopy(model.state_dict()); chosen = epoch
    model.load_state_dict(state); test = per_query(model, ds.test_loader)
    t = np.asarray([q[1:] for q in test]).mean(0)
    json.dump(dict(dataset=DATASET, seed=seed, epoch=chosen, validation=best, test=t.tolist(), queries=test, history=history,
                   preset=PRESETS[DATASET], seconds=time.time() - start,
                   parameters=sum(x.numel() for x in model.parameters() if x.requires_grad)),
              open(f"/kaggle/working/clhe_out/{DATASET}/seed{seed}.json", "w"))
    print(f"RESULT {DATASET} seed {seed} epoch {chosen} test R20 {t[0]:.4f} N20 {t[1]:.4f}", flush=True)
    del model, opt, state; torch.cuda.empty_cache()
print("=== ALL SEEDS COMPLETE ===", flush=True)
