# Baseline reruns: CLHE, RaMen, DDBC

Our reruns of three published bundle-construction models, on the same data and splits we use for our own models:

| Model | Paper | Code we ran |
|---|---|---|
| CLHE | Ma et al., WSDM 2024 [`CLHE2024`] | github.com/Xiaohao-Liu/CLHE, commit 74eb236 |
| RaMen | Nguyen et al., ECAI 2025, doi:10.3233/FAIA251022 [`nguyen2025ramen`] | github.com/Rec4Fun/RaMen, commit b96038b |
| DDBC | Tu et al., ICLR 2026 [`tu2026discrete`] | github.com/LiAi16/DDBC, commit e1f4afc, released checkpoints at huggingface.co/liaialley/DDBC |

The code of CLHE, RaMen and DDBC in `*/upstream/code` belongs to their authors and is copied unchanged from the commits
above. Please cite their papers (see References and `CITATIONS.bib`) if you use it. Each folder also holds what we
wrote or changed: a patch against the upstream commit, our runner and export scripts, the Kaggle kernels, and the
outputs (logs and per-query metrics). Data and model checkpoints are not included.

## Layout

```
clhe/   ramen/   ddbc/
  upstream/   code/: the authors' code at the commit above, unchanged
              a patch against that commit, plus small helper scripts we added to that checkout
  scripts/    our runners, exporters and summaries (copied from the private bundlefuse repo, same subfolder names)
  kaggle/     the Kaggle GPU kernels, as pulled from Kaggle (code and kernel-metadata.json)
  results/    logs, per-query test metrics, chosen settings and summaries
```

## CLHE

- `upstream/clhe_74eb236.patch` (apply inside `upstream/code` with `git apply`): a TensorBoard stub, MPS device support, and DataLoader workers set to 0.
  `train_paramcount.py` counts parameters; `timing_cpu.py` times CPU inference.
- `kaggle/clhe-pog-dense`, `clhe-spotify-sparse`: first reproductions from the same Hugging Face data source
  (xhLiu/BundleConstruction). Logs in `results/kaggle_first_runs`.
- `kaggle/clhe-seeds-*`: CLHE with its shipped settings, three seeds, per-query test metrics, on POG, POG_DENSE,
  Spotify_sparse and Spotify. The kernels print the SHA-256 of every split file so they can be checked against ours.
  Outputs in `results/kaggle_seeds`.
- `kaggle/clhe-baselines-*` and `scripts/clhe_baselines`: the neural baselines shipped in CLHE's code (MultiDAE,
  MultiVAE, BiLSTM, HyperGraph, Transformer). Outputs in `results/clhe_baselines`.
- `scripts/ramen_retail/clhe_runner.py`: CLHE on Electronic, Food and Clothing, one of its four shipped presets
  chosen on validation. `results/clhe_retail` (TF-IDF features, clean and published graphs), `results/clhe_blip`
  (BLIP title features, clean graphs; `kaggle/clhe-blip-retail`), `results/clhe_pretrain` (BLIP features with the
  user_item_pretrain purchase-log graph; `kaggle/clhe-pretrain-retail`).
- `kaggle/clhe-budget-*`: CLHE trained on subsets of the training bundles (the subsets are embedded in the kernel).
- `scripts/dials_blip/export_clhe.py`: writes the BLIP-feature exports read by CLHE and RaMen.
- `scripts/simple_baselines/compare_clhe.py`, `scripts/small_data/clhe_cold.py`: comparisons with our model
  (paired tests; cold and warm queries).
- `results/timing`: CPU inference time on POG.

## RaMen

- `upstream/ramen_b96038b.patch` (apply inside `upstream/code` with `git apply`): changes to config.yaml, train.py and utility.py (most of the train.py diff is
  line endings; with whitespace ignored it is 5 lines). `build_iui.py` builds the item-item graph;
  `timing_cpu.py` times CPU inference.
- `kaggle/ramen-repro-pog`, `ramen-repro-spotify`: reproductions on the released POG and Spotify data. Logs in
  `results/kaggle_repro`.
- `scripts/ramen_retail/export.py`: our Electronic, Food and Clothing split in RaMen's format, in two variants:
  `published` (the user-item file BundleRec releases, which contains every test bundle, so RaMen's item graph links
  each held-out item to its seeds) and `clean` (the same file limited to training bundles).
- `ramen_runner.py`, `ramen_runner_gpu.py`, `blip_grid.py`: the released code, with gamma tuned as in the paper.
  Outputs in `results/ramen_retail`.
- `ramen_paper.py`, `ramen_paper_runner.py`, `ramen_paper_search.py`: RaMen as written in the paper, built on the
  released code; the docstring of `ramen_paper.py` lists each place where the released code differs from the paper.
  Outputs in `results/ramen_paper` (Kaggle: `kaggle/ramen-paper-*`) and `results/ramen_paper_cpu_partial`
  (an earlier CPU run that was not finished).
- `export_pretrain.py`: the BLIP export with the user_item_pretrain purchase log as the user-item graph.
  Outputs in `results/ramen_pretrain` (`kaggle/ramen-pretrain-retail`).
- `compare.py`, `compare_all.py`: comparisons with our model.
- `results/timing`: CPU inference time on POG.

## DDBC

- `upstream/code`: DDBC's code, unchanged (we made no edits to it; `scripts/ddbc/run.py` replaces flash_attn at run
  time). `upstream/checkpoint_README.md`: notes on the released checkpoint.
- `scripts/ddbc/run.py`: the released POG_DENSE checkpoint scored on our test queries. flash_attn is CUDA-only, so
  its two calls are replaced by the same computation in PyTorch (the docstring gives the details).
  Output in `results/ddbc`.
- `scripts/ddbc_protocol`: DDBC's own evaluation protocol (random candidate pools) on its own test queries, for our
  models and a simple baseline. Output in `results/ddbc_protocol`.
- `kaggle/ddbc-rerun` and `scripts/ddbc_rerun`: DDBC rerun with its released checkpoints on a Kaggle GPU
  (`export.py` writes the queries, the kernel writes `results/ddbc_rerun/*.npz`), then paired with our model on the
  same pools (`compare.py`).

## Running the scripts

The scripts are a record of what was run. They import modules from the private `bundlefuse` and `dials` repositories
(data loading, statistics, our models) and expect the upstream checkouts next to them, so they do not run from this
repository alone. The run command is in each script's docstring.

## References

BibTeX entries for everything below are in `CITATIONS.bib`. The CLHE, DDBC and BundleRec entries are copied from
the citation sections of their repositories.

Models
- [`CLHE2024`] Yunshan Ma, Xiaohao Liu, Yinwei Wei, Zhulin Tao, Xiang Wang, Tat-Seng Chua. Leveraging Multimodal
  Features and Item-level User Feedback for Bundle Construction. WSDM 2024. Code: github.com/Xiaohao-Liu/CLHE.
- [`nguyen2025ramen`] Huy-Son Nguyen, Quang-Huy Nguyen, Duc-Hoang Pham, Duc-Trong Le, Hoang-Quynh Le, Padipat
  Sitkrongwong, Atsuhiro Takasu, Masoud Mansoury. RaMen: Multi-Strategy Multi-Modal Learning for Bundle
  Construction. ECAI 2025, IOS Press, doi:10.3233/FAIA251022. Code: github.com/Rec4Fun/RaMen.
- [`tu2026discrete`] Teng Tu, Ai Li, Yunshan Ma, Shuo Xu, Xiaohao Liu, Haokai Ma, Liang Pang, Tat-Seng Chua. Discrete
  Diffusion for Bundle Construction. ICLR 2026, openreview.net/forum?id=dKyhgfe50H. Code: github.com/LiAi16/DDBC.

Data
- Electronic, Food, Clothing: BundleRec, github.com/BundleRec/bundle_recommendation [`sun2022revisiting`,
  `sun2024revisiting`].
- POG, POG_DENSE, Spotify_sparse, Spotify: the release of CLHE [`CLHE2024`] (Hugging Face xhLiu/BundleConstruction),
  built from POG [`chen2019pog`] and the Spotify Million Playlist Dataset [`chen2018recsys`].

Features
- BLIP [`li2022blip`], for the item-title vectors in the `*_blip` runs.
