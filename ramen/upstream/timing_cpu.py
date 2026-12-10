"""Measure RaMen inference time on CPU (POG). Forward cost is weight-independent, so no training needed.
Reports params + ms/bundle for propagate()+evaluate() over the test set."""
import os, time, yaml, torch
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import models
from utility import Datasets

conf = yaml.safe_load(open("./config.yaml"))["pog"]
conf.update(dict(gpu="0", dataset="pog", model="RAMEN", info="", lr=1e-4, reg=1e-5,
                 item_augment="NA", bundle_ratio=0.5, bundle_augment="ID", dropout_rate=0.2, noise_weight=0.02,
                 cl_temp=0.2, cl_alpha=0, bundle_cl_temp=0.2, bundle_cl_alpha=0.1, attention='', trans_layer=1,
                 num_token=200, seed=2306, epoch=-1, multiGPU=False, wandb=0, custom_log_path="",
                 iui_path="iui_edge_index", bundle_alpha=1.0, item_alpha=1.0, alpha_residual=1.0,
                 hyper_num=4, n_layer_gat=4, alpha_bundle_loss=0.05, alpha_item_loss=0.1, residual_type=0))
conf["device"] = torch.device("cpu")
ds = Datasets(conf)
conf["num_users"], conf["num_bundles"], conf["num_items"] = ds.num_users, ds.num_bundles, ds.num_items
conf["embedding_size"] = conf["embedding_sizes"][0]
conf["num_layers"] = conf["num_layerss"][0]
conf["l2_reg"] = conf["l2_regs"][0]

model = getattr(models, "RAMEN")(conf, ds.graphs, ds.features).to("cpu")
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
print(f"RaMen POG CPU | params {nparam:,} | n_items {ds.num_items:,} | "
      f"inference {dt:.2f}s / {nb} bundles = {1000*dt/nb:.2f} ms/bundle", flush=True)
