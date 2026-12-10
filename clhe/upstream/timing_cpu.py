"""Measure CLHE inference time on CPU (POG). Forward cost is weight-independent, so no training needed.
Reports params + ms/bundle for propagate()+evaluate() over the test set."""
import os, time, yaml, torch
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import models
from utility import Datasets

conf = yaml.safe_load(open("./config.yaml"))["pog"]
conf.update(dict(gpu="", dataset="pog", model="CLHE", info="", lr=1e-3, reg=1e-5,
                 item_augment="FN", bundle_ratio=0.5, bundle_augment="ID", dropout_rate=0.2,
                 noise_weight=0.02, cl_temp=0.5, cl_alpha=2, bundle_cl_temp=0.01, bundle_cl_alpha=0.5,
                 attention='', trans_layer=1, num_token=200, seed=2023, epoch=-1))
conf["device"] = torch.device("cpu")
ds = Datasets(conf)
conf["num_users"], conf["num_bundles"], conf["num_items"] = ds.num_users, ds.num_bundles, ds.num_items
conf["embedding_size"] = conf["embedding_sizes"][0]
conf["num_layers"] = conf["num_layerss"][0]
conf["l2_reg"] = conf["l2_regs"][0]

model = getattr(models, "CLHE")(conf, ds.graphs, ds.features).to("cpu")
model.eval()
nparam = sum(p.numel() for p in model.parameters() if p.requires_grad)

nb = 0
with torch.no_grad():
    t0 = time.time()
    rs = model.propagate()
    for index, b_i_input, seq_b_i_input, b_i_gt in ds.test_loader:
        _ = model.evaluate(rs, (index, b_i_input, seq_b_i_input))
        nb += index.shape[0]
    dt = time.time() - t0
print(f"CLHE POG CPU | params {nparam:,} | n_items {ds.num_items:,} | "
      f"inference {dt:.2f}s / {nb} bundles = {1000*dt/nb:.2f} ms/bundle", flush=True)
