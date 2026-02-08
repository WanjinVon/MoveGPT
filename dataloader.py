# dataloader.py
import os
import glob
import math
from typing import List, Dict, Iterator, Optional

import torch
from torch.utils.data import Dataset, DataLoader
from torch.utils.data import Sampler


def parse_city_from_filename(path: str) -> str:
    """ """
    base = os.path.basename(path)           # El_Paso_train.txt
    stem = os.path.splitext(base)[0]        # El_Paso_train
    city = stem.rsplit("_", 1)[0]           # El_Paso
    return city


class TrajDataset(Dataset):
    """ """

    def __init__(self, data_root: str, split: List[str], B: int, T: int, few_shot: Optional[float] = None):
        self.B = int(B)
        self.T = int(T)
        self.split = list(split)
        self.few_shot = few_shot

        assert self.B > 0 and self.T > 0, "B and T must be positive integers"

        all_txt = sorted(glob.glob(os.path.join(data_root, "*.txt")))
        city_set = set(self.split)
        self.files = [p for p in all_txt if parse_city_from_filename(p) in city_set]

        if len(self.files) == 0:
            raise FileNotFoundError(
                f"[TrajDataset] No txt file found under {data_root} for split={self.split}."
            )

        print(f"[TrajDataset] found {len(self.files)} city files for split={self.split}")

        self.data: List[List[torch.Tensor]] = []
        self.city_of_index: List[str] = []

        by_city_indices: Dict[str, List[int]] = {}

        for fp in self.files:
            city = parse_city_from_filename(fp)
            city_data = self.load_traj(fp)  # List[[traj_tensor, city]]

            if self.few_shot is not None and self.few_shot > 0 and self.few_shot < 1.0:
                n = int(self.few_shot * len(city_data))
                n = (n // self.B) * self.B
                city_data = city_data[:n]

            m = (len(city_data) // self.B) * self.B
            city_data = city_data[:m]

            if len(city_data) == 0:
                print(f"[TrajDataset][warn] city={city} after truncation has 0 samples. file={fp}")
                continue

            start = len(self.data)
            self.data.extend(city_data)
            self.city_of_index.extend([city] * len(city_data))

            idxs = list(range(start, start + len(city_data)))
            by_city_indices[city] = idxs

        if len(self.data) == 0:
            raise RuntimeError("[TrajDataset] Dataset is empty: few_shot may be too small or per-city samples < B.")

        self.batch_groups: List[List[int]] = []
        for city, idxs in by_city_indices.items():
            for j in range(0, len(idxs), self.B):
                self.batch_groups.append(idxs[j:j + self.B])

        if len(self.batch_groups) == 0:
            raise RuntimeError("[TrajDataset] batch_groups is empty: check B, few_shot, and data size.")

        print(f"[TrajDataset] total samples={len(self.data)}, total city-batches={len(self.batch_groups)}")

    def load_traj(self, filename: str):
        """ """
        with open(filename, "r", encoding="utf-8") as f:
            lines = f.readlines()

        size = (len(lines) // self.B) * self.B
        lines = lines[:size]

        city = parse_city_from_filename(filename)
        data = []

        for line in lines:
            traj = []
            line = line.strip()
            if not line:
                continue

            parts_all = line.split(" ")
            if len(parts_all) < 2:
                continue

            trajs = parts_all[1]
            parts = trajs.strip().split(";")

            for part in parts:
                if not part:
                    continue
                location, day, time = part.split(",")
                day = int(day)
                if day == 0:
                    day = 7
                time = int(time)
                traj.append([int(location) + 2, time, day])

            need = (self.T + 1) - len(traj)
            if need > 0:
                traj.extend([[0, 0, 0] for _ in range(need)])

            traj = traj[: self.T + 1]
            traj = torch.tensor(traj, dtype=torch.long)

            data.append([traj, city])

        return data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx: int):
        """ """
        traj, city = self.data[idx]

        x = traj[:-1, 0]
        y = traj[1:, 0]

        ts_his = traj[:-1, 1]
        ts_next = traj[1:, 1]
        day_his = traj[:-1, 2]
        day_next = traj[1:, 2]

        ts_next_target = ts_next.clone()
        ts_next_target[y == 0] = -100

        return x, y, ts_his, day_his, ts_next_target, city


class CityBatchDistributedSampler(Sampler[List[int]]):
    """ """

    def __init__(
        self,
        dataset: TrajDataset,
        num_replicas: Optional[int] = None,
        rank: Optional[int] = None,
        shuffle: bool = True,
        seed: int = 0,
        drop_last: bool = False,
    ):
        import torch.distributed as dist

        if num_replicas is None:
            num_replicas = dist.get_world_size()
        if rank is None:
            rank = dist.get_rank()

        self.dataset = dataset
        self.num_replicas = int(num_replicas)
        self.rank = int(rank)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.drop_last = bool(drop_last)
        self.epoch = 0

        self.num_batches = len(self.dataset.batch_groups)

        if self.drop_last:
            self.num_batches_per_replica = self.num_batches // self.num_replicas
        else:
            self.num_batches_per_replica = int(math.ceil(self.num_batches / self.num_replicas))

        self.total_size = self.num_batches_per_replica * self.num_replicas

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)

    def __iter__(self) -> Iterator[List[int]]:
        indices = list(range(self.num_batches))

        if self.shuffle:
            g = torch.Generator()
            g.manual_seed(self.seed + self.epoch)
            perm = torch.randperm(len(indices), generator=g).tolist()
            indices = [indices[i] for i in perm]

        if not self.drop_last:
            if len(indices) < self.total_size:
                indices += indices[: (self.total_size - len(indices))]
        else:
            indices = indices[: self.total_size]

        indices_rank = indices[self.rank : self.total_size : self.num_replicas]

        for bi in indices_rank:
            yield self.dataset.batch_groups[bi]

    def __len__(self) -> int:
        return self.num_batches_per_replica


def build_city_batch_dataloader(
    data_root: str,
    split: List[str],
    B: int,
    T: int,
    few_shot: Optional[float],
    num_workers: int = 4,
    pin_memory: bool = True,
    shuffle: bool = True,
    seed: int = 0,
    drop_last: bool = False,
) -> DataLoader:
    """ """
    ds = TrajDataset(data_root=data_root, split=split, B=B, T=T, few_shot=few_shot)
    bs = CityBatchDistributedSampler(ds, shuffle=shuffle, seed=seed, drop_last=drop_last)

    dl = DataLoader(
        ds,
        batch_sampler=bs,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=(num_workers > 0),
        prefetch_factor=4 if num_workers > 0 else None,
    )
    return dl
