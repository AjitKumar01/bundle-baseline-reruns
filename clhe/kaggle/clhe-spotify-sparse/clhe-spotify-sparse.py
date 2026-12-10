"""Kaggle GPU reproduction of CLHE (WSDM'24) on a bundle dataset, from the SAME HF source
(xhLiu/BundleConstruction). Fills a missing CLHE cell in our results matrix.
Prints CLHE's best test Recall@10/@20 and NDCG@10/@20.
Settings: Accelerator=GPU, Internet=ON.
"""
import os, subprocess, shutil
DATASET = "spotify_sparse"          # pog_dense | spotify_sparse
HP = {
    "pog_dense":      '--item_augment="MD" --bundle_augment="ID" --bundle_ratio=0.5 --bundle_cl_temp=0.05 --bundle_cl_alpha=2 --cl_temp=0.5 --cl_alpha=0.1',
    "spotify_sparse": '--item_augment="MD" --bundle_augment="ID" --bundle_ratio=0.05 --bundle_cl_temp=1 --bundle_cl_alpha=1 --cl_temp=0.2 --cl_alpha=0.1',
}[DATASET]

CONFIG = """pog:
  data_path: './datasets/'
  batch_size_train: 256
  batch_size_test: 1024
  topk: [5, 10, 20, 40, 80]
  neg_num: 1
  embedding_sizes: [64]
  num_layerss: [1]
  lrs: [1.0e-3]
  l2_regs: [1.0e-5]
  epochs: 50
  test_interval: 2

pog_dense:
  data_path: './datasets/'
  batch_size_train: 256
  batch_size_test: 1024
  topk: [5, 10, 20, 40, 80]
  neg_num: 1
  embedding_sizes: [64]
  num_layerss: [1]
  lrs: [1.0e-3]
  l2_regs: [1.0e-5]
  epochs: 50
  test_interval: 2

spotify:
  data_path: './datasets/'
  batch_size_train: 256
  batch_size_test: 256
  topk: [10, 20, 40, 80]
  neg_num: 1
  embedding_sizes: [64]
  num_layerss: [1]
  lrs: [1.0e-3]
  l2_regs: [1.0e-5]
  epochs: 100
  test_interval: 2

spotify_sparse:
  data_path: './datasets/'
  batch_size_train: 256
  batch_size_test: 256
  topk: [10, 20, 40, 80]
  neg_num: 1
  embedding_sizes: [64]
  num_layerss: [1]
  lrs: [1.0e-3]
  l2_regs: [1.0e-5]
  epochs: 100
  test_interval: 2
"""


def sh(c):
    print("$", c, flush=True); subprocess.run(c, shell=True, check=True)


sh("pip -q install huggingface_hub tensorboardX tensorboard pyyaml 2>/dev/null || true")
sh("rm -rf CLHE && git clone -q https://github.com/Xiaohao-Liu/CLHE.git")
os.chdir("CLHE")
open("config.yaml", "w").write(CONFIG)
sh("rm -rf datasets && mkdir -p datasets/%s" % DATASET)

from huggingface_hub import list_repo_files, hf_hub_download
REPO = "xhLiu/BundleConstruction"
for f in list_repo_files(REPO, repo_type="dataset"):
    if f.startswith(DATASET + "/") and not f.endswith("/"):
        try:
            p = hf_hub_download(REPO, f, repo_type="dataset")
            shutil.copy(p, "datasets/%s/%s" % (DATASET, os.path.basename(f)))
            print("got", os.path.basename(f), flush=True)
        except Exception as e:
            print("skip", f, e, flush=True)
print("DATASET FILES:", sorted(os.listdir("datasets/" + DATASET)), flush=True)

sh('python3 -u train.py -g 0 --dataset="%s" --model="CLHE" %s' % (DATASET, HP))
print("=== CLHE run on %s complete ===" % DATASET, flush=True)
