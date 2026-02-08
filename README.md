# Anonymous MoveGPT Repo

This repository contains a minimal, anonymized training/evaluation pipeline for MoveGPT (Transformer + MoE) with optional city-level metadata conditioning.

## Files

- `model.py`
  - Defines `Traj_Config` and `MoveGPT`.
  - Core model: causal Transformer blocks + MoE FFN + modality residual experts.
  - Shared location-feature encoder (`Vocab_emb`) builds token embeddings from per-location features (POI / geo / pop).
  - Output heads:
    - location prediction via cosine-similarity against a per-city candidate vocabulary embedding table
    - next time-bin prediction (48-way)

- `dataloader.py`
  - `TrajDataset`: loads per-city trajectory text files and returns tensors:
    `x, y, ts_his, day_his, ts_next_target, city`
  - `CityBatchDistributedSampler`: constructs *city-homogeneous* batches for DDP, so each batch contains samples from one city only.
  - `build_city_batch_dataloader`: helper to build a `DataLoader` using the batch sampler.

- `utils.py`
  - Training loop with early stopping: `train_stop_ddp(...)`
  - Validation: `validate_epoch_ddp(...)` (per-city Acc@1 + overall mean)
  - Final test stage: `test_epoch_ddp(...)` (per-city and overall loc@{1,3,5,10})
  - Includes vocabulary/meta caching utilities used by train/val/test.

- `train_ddp.py`
  - Entry point for distributed training (torchrun / NCCL).
  - Auto-infers city sets from dataset folders and vocab files when `--city` / `--target_city` are omitted.
  - Runs:
    1) training with early stopping
    2) final test stage using the best checkpoint

## Environment

- Python 3.9+
- PyTorch (CUDA build recommended)
- Recommended packages:
  - numpy, tqdm

Example install:
```bash
pip install torch numpy tqdm
```

## Dataset Layout

Point `--data_root` to a directory with this structure:

```
data_root/
  train/              # trajectory txt files
  val/                # trajectory txt files
  test/               # trajectory txt files
  location_feature/   # per-city vocab features
  city_meta/          # per-city meta vectors
```

### Trajectory text format

Each line:
```
<user_id> <loc,day,time;loc,day,time;...>
```

- `loc` is an integer location id.
- `day` is 1..7 (0 will be mapped to 7).
- `time` is an integer time-bin (expected 0..47).
- The loader pads to length `T+1` and uses `0` as padding token.
- Location ids are shifted by `+2` to reserve special ids.

### Location feature vocab

For each city, provide:
- `location_feature/{city}_vocab.npy`

This is a 2D array `[num_locations, feature_dim]` containing per-location features.
The pipeline pads **two rows** of zeros at the top to match the `+2` id offset.

### City meta

For each city, provide:
- `city_meta/{city}_meta.npy`

This must be a 1D vector of length **47** (float32 recommended).

## Training (DDP)

Run with torchrun (example with 4 GPUs):
```bash
torchrun --nproc-per-node=4 --master_port=12345 train_ddp.py \
  --data_root ./data \
  --runs_root ./runs \
  --B 32 --T 144 \
  --n_layer 4 --n_head 4 --n_embd 256 \
  --epoch 50 --lr 3e-4 \
  --vocab_on_gpu
```

Notes:
- If `--city` and `--target_city` are omitted, they are inferred automatically:
  - primary source: `location_feature/*_vocab.npy`
  - secondary source: `{train,val,test}` folder contents
- Logs and checkpoints are written under:
  - `runs_root/<run_name>/logs/`
  - `runs_root/<run_name>/ckpt/`

## Outputs

Under `runs_root/<run_name>/`:

- `run_meta.json` : run configuration and inferred city lists
- `logs/train.tsv`
- `logs/val_<city>.tsv`
- `logs/val_overall.tsv`
- `ckpt/best_<city>.pth`
- `ckpt/best_overall_acc.pth`
- `ckpt/last.pth`
- `logs/test.tsv`
- `logs/test_summary.json`

## Reproducibility

Use `--seed` to control RNG seeds. The training script sets deterministic flags for CuDNN.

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
