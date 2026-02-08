from dataloader import TrajDataset, CityBatchDistributedSampler
from torch.utils.data.distributed import DistributedSampler
import glob
import json
import hashlib
import datetime
from torch.nn.parallel import DistributedDataParallel as DDP
from model import Traj_Config, MoveGPT
import torch.distributed as dist
from utils import train_stop_ddp, test_epoch_ddp
from torch.utils.data import DataLoader
import argparse
import random
import os
import numpy as np
import torch
from torch.nn import functional as F
torch.cuda.empty_cache()  # Clear the cache



def _cities_from_trainval(root: str):
    subdirs = [d for d in os.listdir(
        root) if os.path.isdir(os.path.join(root, d))]
    if subdirs:
        return sorted(subdirs)

    cities = set()
    for p in glob.glob(os.path.join(root, "*.txt")):
        name = os.path.basename(p)

        for split in ("train", "val", "test"):
            suffix = f"_{split}.txt"
            if name.endswith(suffix):
                city = name[:-len(suffix)]
                if city:
                    cities.add(city)
                break

    return sorted(cities)


def set_random_seed(seed: int):
    """ """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def cities_hash_tag(cities):
    s = ",".join(sorted(cities))
    h = hashlib.sha1(s.encode("utf-8")).hexdigest()[:8]
    return f"cities{len(cities)}_{h}"


def _list_subdirs(path: str):
    if not os.path.isdir(path):
        return []
    out = []
    for name in os.listdir(path):
        p = os.path.join(path, name)
        if os.path.isdir(p):
            out.append(name)
    return sorted(out)


def _cities_from_vocab(vocab_root: str):
    """ """
    if not os.path.isdir(vocab_root):
        return []
    out = []
    suffix = "_vocab.npy"
    for fn in os.listdir(vocab_root):
        if fn.endswith(suffix):
            out.append(fn[:-len(suffix)])
    return sorted(set(out))

def count_params(m):
    total = sum(p.numel() for p in m.parameters())
    trainable = sum(p.numel() for p in m.parameters() if p.requires_grad)
    return total, trainable


def infer_cities(train_root: str, val_root: str, vocab_root: str):
    """ """


    vocab_cities = _cities_from_vocab(vocab_root)
    train_dirs = _cities_from_trainval(train_root)
    val_dirs = _cities_from_trainval(val_root)

    vocab_set = set(vocab_cities)

    if train_dirs:
        train_set = set(train_dirs)
        train_cities = sorted(
            vocab_set & train_set) if train_set else sorted(vocab_cities)
    else:
        train_cities = vocab_cities[:]

    if val_dirs:
        val_set = set(val_dirs)
        target_cities = sorted(
            vocab_set & val_set) if val_set else sorted(vocab_cities)
    else:
        target_cities = train_cities[:]

    if not vocab_cities:
        raise FileNotFoundError(f"No '*_vocab.npy' found in {vocab_root}")

    if not train_cities:
        train_cities = vocab_cities[:]
    if not target_cities:
        target_cities = train_cities[:]


    return train_cities, target_cities, vocab_cities


def main_ddp():
    parser = argparse.ArgumentParser(description="traj_MOE_MODEL")
    local_rank = int(os.environ.get("LOCAL_RANK", -1))
    if local_rank == -1:
        raise ValueError(
            "LOCAL_RANK environment variable not set. Please use torchrun or similar tools to launch the script.")

    dist.init_process_group(backend='nccl', init_method='env://')
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)

    set_random_seed(520)

    parser.add_argument("--seed", type=int, default=520)
    parser.add_argument("--rank", type=int, default=4)
    parser.add_argument("--n_embd", type=int, default=256)
    parser.add_argument("--n_head", type=int, default=4)
    parser.add_argument("--n_layer", type=int, default=4)
    parser.add_argument("--B", type=int, default=32, help='batch size')
    parser.add_argument("--T", type=int, default=144,
                        help="max trajectory length")
    parser.add_argument("--city", nargs="*", default=[],
                        help="Training cities (optional). If omitted, inferred from data_root.")
    parser.add_argument("--target_city", nargs="*", default=[],
                        help="Validation cities (optional). If omitted, inferred from data_root.")

    # ✅ single data root
    parser.add_argument("--data_root", type=str, default="./data",
                        help="root contains train/ val/ test/ location_feature/")
    parser.add_argument("--runs_root", type=str, default="./runs",
                        help="Runs root directory (optional). Default: ./runs")
    parser.add_argument("--run_prefix", type=str, default="test",
                        help="Run name prefix (optional). Prepended before timestamp.")
    parser.add_argument("--few_shot", type=float, default=1.0)
    parser.add_argument("--epoch", type=int, default=50)
    parser.add_argument("--lr", type=float, default=3e-4, help='learning rate')

    # vocab cache placement
    parser.add_argument("--vocab_on_gpu", action="store_true",
                        help="cache all city vocabs on GPU (fast, uses VRAM). default: CPU cache")
    args = parser.parse_args()

    set_random_seed(args.seed)

    # auto paths
    train_root = os.path.join(args.data_root, "train")
    val_root = os.path.join(args.data_root, "val")
    test_root = os.path.join(args.data_root, "test")
    vocab_root = os.path.join(args.data_root, "location_feature")
    city_meta_root = os.path.join(os.path.dirname(vocab_root), "city_meta")


    # fail fast
    if dist.get_rank() == 0:
        for p in [train_root, val_root, vocab_root]:
            if not os.path.isdir(p):
                raise FileNotFoundError(f"Missing directory: {p}")
    dist.barrier()

    inferred_train_cities, inferred_target_cities, vocab_cities = infer_cities(
        train_root, val_root, vocab_root)

    if not args.city:
        args.city = inferred_train_cities
    if not args.target_city:
        args.target_city = inferred_target_cities

    vocab_set = set(vocab_cities)
    args.city = [c for c in args.city if c in vocab_set]
    args.target_city = [c for c in args.target_city if c in vocab_set]

    if not args.city:
        raise ValueError("After filtering by vocab files, args.city is empty.")
    if not args.target_city:
        args.target_city = args.city[:]

    timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    train_tag = cities_hash_tag(args.city)
    val_tag = cities_hash_tag(args.target_city)

    runs_root = args.runs_root.strip()
    if runs_root == "":
        runs_root = os.path.join(args.data_root, "runs")
    runs_root = os.path.abspath(runs_root)

    run_prefix = args.run_prefix.strip()
    if run_prefix != "" and not run_prefix.endswith("_"):
        run_prefix = run_prefix + "_"

    run_name = (
        f"{run_prefix}{timestamp}"
        f"_T{args.T}_B{args.B}"
        f"_L{args.n_layer}_E{args.n_embd}_H{args.n_head}"
        f"_shot{args.few_shot}"
        f"_lr{args.lr}"
        f"_seed{args.seed}"
        f"_{train_tag}_val{val_tag}"
    )

    log_dir = os.path.join(runs_root, run_name)

    if dist.get_rank() == 0:
        os.makedirs(runs_root, exist_ok=True)
        os.makedirs(log_dir, exist_ok=True)

        meta = {
            "timestamp": timestamp,
            "run_name": run_name,
            "data_root": args.data_root,
            "train_root": train_root,
            "val_root": val_root,
            "test_root": test_root,
            "vocab_root": vocab_root,
            "train_cities": sorted(args.city),
            "target_cities": sorted(args.target_city),
            "vocab_cities": sorted(vocab_cities),
            "seed": args.seed,
            "B": args.B,
            "T": args.T,
            "few_shot": args.few_shot,
            "epoch": args.epoch,
            "lr": args.lr,
            "n_embd": args.n_embd,
            "n_head": args.n_head,
            "n_layer": args.n_layer,
            "vocab_on_gpu": bool(args.vocab_on_gpu),
            "train_tag": train_tag,
            "val_tag": val_tag,
        }
        with open(os.path.join(log_dir, "run_meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

        print(f"[run] {log_dir}")
        print(
            f"[cities] train={len(args.city)} target={len(args.target_city)}")
        print(f"[run_meta] {os.path.join(log_dir, 'run_meta.json')}")
    dist.barrier()

    # config
    config = Traj_Config(n_embd=args.n_embd,
                         n_head=args.n_head, n_layer=args.n_layer)

    # model

    base_model = MoveGPT(config).to(device)
    total = sum(p.numel() for p in base_model.parameters())
    trainable = sum(p.numel() for p in base_model.parameters() if p.requires_grad)

    print(f"Total params: {total/1e6:.2f}M | Trainable params: {trainable/1e6:.2f}M")

    if local_rank == 0:
        print(">>> Using Traj_Model (full softmax)")

    model = DDP(
        base_model,
        device_ids=[device],
        output_device=device,
        find_unused_parameters=True
    )

    # loaders
    train_dataset = TrajDataset(train_root, args.city, args.B, args.T, args.few_shot)
    train_batch_sampler = CityBatchDistributedSampler(
        train_dataset, shuffle=True, seed=args.seed, drop_last=False
    )
    train_loader = DataLoader(
        train_dataset,
        batch_sampler=train_batch_sampler,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=4
    )

    val_loaders = []
    for city in args.target_city:
        city_list = [city]
        val_dataset = TrajDataset(
            val_root, city_list, 8, args.T, args.few_shot)
        val_sampler = DistributedSampler(val_dataset)
        # val_loader = DataLoader(val_dataset, batch_size=8, sampler=val_sampler)
        val_loader = DataLoader(
            val_dataset,
            batch_size=8,
            sampler=val_sampler,
            num_workers=2,
            pin_memory=True,
            persistent_workers=True,
            prefetch_factor=2
        )

        val_loaders.append(val_loader)

    valid_step_interval = len(train_dataset) // args.B // args.rank

    all_cities = sorted(set(args.city) | set(args.target_city))

    # train_stop_ddp(model, train_loader, val_loaders, log_dir, args.lr, args.epoch, valid_step_interval, device, args.target_city, patience=3)
    train_stop_ddp(
        model=model,
        train_loader=train_loader,
        valid_loaders=val_loaders,
        log_dir=log_dir,
        lr=args.lr,
        epoch=args.epoch,
        valid_step_interval=valid_step_interval,
        device=device,
        citys=args.target_city,
        patience=5,
        vocab_root=vocab_root,
        all_cities=all_cities,
        vocab_on_gpu=bool(args.vocab_on_gpu),
        city_meta_root=city_meta_root,
        city_meta_on_gpu=True,
    )

    # ---------------- final test (only add this stage) ----------------
    test_loaders = []
    for city in args.target_city:
        city_list = [city]
        test_dataset = TrajDataset(test_root, city_list, 8, args.T, args.few_shot)
        test_sampler = DistributedSampler(test_dataset, shuffle=False)
        test_loader = DataLoader(
            test_dataset,
            batch_size=8,
            sampler=test_sampler,
            num_workers=2,
            pin_memory=True,
            persistent_workers=True,
            prefetch_factor=2
        )
        test_loaders.append(test_loader)

    # select best ckpt -> per-city topk -> DDP reduce -> write summary
    test_epoch_ddp(
        model=model,
        test_loaders=test_loaders,
        device=device,
        log_dir=log_dir,
        citys=args.target_city,
        vocab_root=vocab_root,
        city_meta_root=city_meta_root,
        all_cities=all_cities,
        vocab_on_gpu=bool(args.vocab_on_gpu),
        city_meta_on_gpu=True,
    )


    dist.destroy_process_group()


if __name__ == "__main__":
    main_ddp()
