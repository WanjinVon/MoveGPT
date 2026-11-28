# MoveGPT: A Scalable Foundation Model for Human Mobility Across Cities and Tasks

**Accepted at KDD 2027**

[Paper DOI](https://doi.org/10.1145/3862868.3871303) | [Code](https://github.com/WanjinVon/MoveGPT)

Wanjin Feng¹, Chonghua Han¹, Yuan Yuan²*, Jingtao Ding¹, Haoyu He³, Qi R. Wang³, Yong Li¹*

¹ Tsinghua University · ² New York University · ³ Northeastern University  
*Corresponding authors.

## Overview

MoveGPT learns a shared mobility backbone that can be reused across cities and tasks. Cities have different location vocabularies, urban environments, and mobility patterns. MoveGPT addresses these differences by representing locations through shared features and retrieving predictions from each city's candidate locations.

The model combines:

- **A unified multimodal location encoder** that represents locations using points of interest (POIs), geographic features, and popularity.
- **A GPT-style causal Transformer with dynamic retrieval** that models mobility histories and scores city-specific candidates without a fixed global location vocabulary.
- **Modality-Residual Augmentation Mixture-of-Experts (MRA-MoE)** for context-adaptive multimodal fusion.
- **Bounded city-conditioned LayerNorm (CityLN)** for cross-city calibration.

Pretraining jointly optimizes next-location prediction and an auxiliary next-time-bin objective.

## Experiments in the paper

The study covers **51 cities across seven countries** and **five mobility tasks**. Models are pretrained on U.S. mobility data and evaluated on both familiar and unseen cities.

| Task | Evaluation |
| --- | --- |
| Next-location prediction | In-domain prediction and zero-shot transfer to unseen cities |
| Trajectory generation | Radius-conditioned generation |
| Long-horizon forecasting | Autoregressive prediction over extended horizons |
| Anomaly detection | Identification of anomalous mobility trajectories |
| Next-visit interval prediction | Temporal transfer from the pretrained backbone |

The five main U.S. zero-shot targets are Raleigh, Omaha, Minneapolis, Virginia Beach, and Oakland. International evaluation covers Tokyo (Japan), Moscow (Russia), São Paulo (Brazil), Mumbai (India), Sydney (Australia), and Nairobi (Kenya).

## Repository contents

This release provides the core MoveGPT model, distributed training, and next-location evaluation. The downstream experiments described in the paper use additional task-specific pipelines that are not included in this release.

| File | Purpose |
| --- | --- |
| `model.py` | Multimodal location encoder, Transformer, MRA-MoE, CityLN, and prediction heads |
| `dataloader.py` | Trajectory loading and city-homogeneous batch sampling |
| `train_ddp.py` | Distributed training entry point and final test evaluation |
| `utils.py` | Training loop, early stopping, evaluation, and feature caching |

Trajectory data, precomputed location features, city descriptors, and pretrained checkpoints are not bundled with the code.

## Installation

Use Python 3.9 or later and a CUDA-enabled PyTorch installation. The training entry point uses `torchrun` with the NCCL backend and requires an NVIDIA GPU.

```bash
git clone https://github.com/WanjinVon/MoveGPT.git
cd MoveGPT
pip install torch numpy tqdm
```

Choose a PyTorch build compatible with your CUDA environment.

## Data preparation

Provide trajectory splits, location features, and city descriptors under one data directory. Use the same city identifier in filenames and command-line arguments.

```text
data/
├── train/
│   ├── NewYork_train.txt
│   └── ...
├── val/
│   ├── NewYork_val.txt
│   └── ...
├── test/
│   ├── NewYork_test.txt
│   └── ...
├── location_feature/
│   ├── NewYork_vocab.npy
│   └── ...
└── city_meta/
    ├── NewYork_meta.npy
    └── ...
```

### Trajectories

Each line contains a user identifier followed by a sequence of visits:

```text
<user_id> <loc,day,time;loc,day,time;...>
```

For example:

```text
user_001 0,1,16;3,1,18;7,1,20
```

- `loc`: a zero-based row index in the city's location feature array.
- `day`: day index from 1 to 7. The loader maps 0 to 7.
- `time`: half-hour slot from 0 to 47.

The loader shifts location IDs by two to reserve special IDs and uses zero for padding. It constructs input and next-visit target sequences from trajectories padded to length `T + 1`.

For the paper's data protocol, use 500 m spatial grids, three-day trajectory windows, at least 14 visits per trajectory, and user-disjoint training, validation, and test splits. See the paper for the full preprocessing procedure.

### Location features

Store each city's features in `location_feature/{city}_vocab.npy` as a two-dimensional array with one row per location. The encoder reads the following columns using zero-based indexing:

| Feature | Array slice |
| --- | --- |
| POI features, 34 dimensions | `[:, 0:34]` |
| Geographic features, 2 dimensions | `[:, 68:70]` |
| Popularity rank, values 0–7 | `[:, -1]` |

Preserve these column positions when preparing the array. The pipeline adds two zero rows to align features with the shifted location IDs, so input arrays should contain only the original location rows.

### City descriptors

Store a 47-dimensional floating-point vector in `city_meta/{city}_meta.npy` for each city used by the pipeline. This descriptor summarizes the city's spatial distribution and POI composition. Its construction is described in the paper's implementation details.

## Training and evaluation

The following example trains on New York, Los Angeles, Chicago, Houston, and Phoenix using four GPUs. Prepare all five cities in the data directory before running it.

```bash
torchrun --nproc-per-node=4 --master_port=12345 train_ddp.py \
  --data_root ./data \
  --runs_root ./runs \
  --city NewYork LosAngeles Chicago Houston Phoenix \
  --target_city NewYork LosAngeles Chicago Houston Phoenix \
  --B 32 --T 144 \
  --n_layer 6 --n_head 4 --n_embd 128 \
  --epoch 50 --lr 3e-4 \
  --vocab_on_gpu
```

Set `--nproc-per-node=1` to use a single GPU. The optional `--vocab_on_gpu` flag caches vocabulary features on the GPU and can be omitted when GPU memory is limited.

`--city` specifies training cities. `--target_city` specifies cities used for validation and final testing. The example uses the same cities for both, corresponding to in-domain evaluation. If omitted, city lists are inferred from the data directory.

The command explicitly uses the paper's six-layer configuration. The paper uses embedding dimension 128 for in-domain prediction and next-visit interval prediction, and 256 for data scaling and other experiments unless varied in the model-scaling study. Other shared settings include four attention heads, maximum trajectory length 144, batch size 32, and AdamW with learning rate `3e-4`.

Training includes validation-based early stopping. The script then evaluates `best_overall_acc.pth` on the test split and reports next-location Acc@1, Acc@3, Acc@5, and Acc@10. Validation's overall score averages city scores equally, while the overall test score pools valid prediction targets across cities.

### Outputs

Each run writes its configuration, logs, and checkpoints under `--runs_root`:

```text
runs/<run_name>/
├── run_meta.json
├── logs/
│   ├── train.tsv
│   ├── val_<city>.tsv
│   ├── val_overall.tsv
│   ├── test.tsv
│   └── test_summary.json
└── ckpt/
    ├── best_<city>.pth
    ├── best_overall_acc.pth
    └── last.pth
```

## Citation

If you use MoveGPT in your research, please cite:

```bibtex
@inproceedings{feng2027movegpt,
  author    = {Feng, Wanjin and Han, Chonghua and Yuan, Yuan and
               Ding, Jingtao and He, Haoyu and Wang, Qi R. and Li, Yong},
  title     = {{MoveGPT}: A Scalable Foundation Model for Human Mobility Across Cities and Tasks},
  booktitle = {Proceedings of the 33rd ACM SIGKDD Conference on Knowledge Discovery and Data Mining V.1},
  year      = {2027},
  publisher = {Association for Computing Machinery},
  doi       = {10.1145/3862868.3871303}
}
```

## License

MIT License

Copyright (c) 2026

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
