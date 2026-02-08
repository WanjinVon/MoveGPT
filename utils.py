import glob
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import Adam
from tqdm import tqdm
import pickle
import os
import json
import torch.nn.functional as F
import math

def gather_poi(vocab_tensor: torch.Tensor, x_idx: torch.Tensor) -> torch.Tensor:
    if vocab_tensor.device != x_idx.device:
        vocab_tensor = vocab_tensor.to(x_idx.device, non_blocking=True)
    flat = x_idx.view(-1)
    out = vocab_tensor.index_select(0, flat)
    return out.view(*x_idx.shape, vocab_tensor.size(1))

# ---------------- accuracy helper ----------------
def _extract_logits(output: dict):
    if isinstance(output, dict):
        for k in ("logits", "y_logits", "pred_logits"):
            if k in output and torch.is_tensor(output[k]):
                return output[k]
        for k in ("pred", "y_pred", "pred_ids"):
            if k in output and torch.is_tensor(output[k]):
                return output[k]
    return None

def compute_top1_acc(output: dict, y_true: torch.Tensor):
    """ """
    t = _extract_logits(output)
    if t is None:
        return 0, 0

    y = y_true.detach()

    mask = (y != 0) & (y != -100)

    if t.dtype.is_floating_point:
        # logits: [..., V]
        pred = torch.argmax(t, dim=-1)
    else:
        pred = t

    #   pred: [B,T] vs y: [B,T]
    #   pred: [B]   vs y: [B]
    if pred.shape != y.shape:
        pred_f = pred.reshape(-1)
        y_f = y.reshape(-1)
        m_f = mask.reshape(-1)
        L = min(pred_f.numel(), y_f.numel())
        if L == 0:
            return 0, 0
        pred_f = pred_f[:L]
        y_f = y_f[:L]
        m_f = m_f[:L]
        correct = (pred_f[m_f] == y_f[m_f]).sum().item()
        total = m_f.sum().item()
        return int(correct), int(total)

    correct = (pred[mask] == y[mask]).sum().item()
    total = mask.sum().item()
    return int(correct), int(total)

def validate_epoch_ddp(model, valid_loaders, device,
                       vocab_cache, vocab_on_gpu,
                       city_meta_cache,
                       logs_dir, ckpt_dir,
                       epoch_no, global_step,
                       best_city_acc,  # dict: city->best_acc
                       best_overall_acc,
                       rank):
    """ """
    model.eval()
    val_accs = {}

    with torch.no_grad():
        for valid_loader in valid_loaders:
            correct_local = 0
            total_local = 0
            last_city = None

            for valid_batch in valid_loader:
                x_val     = valid_batch[0].to(device, non_blocking=True)
                y_val     = valid_batch[1].to(device, non_blocking=True)
                ts_v      = valid_batch[2].to(device, non_blocking=True)
                dow_v     = valid_batch[3].to(device, non_blocking=True)
                ts_next_v = valid_batch[4].to(device, non_blocking=True)

                val_city = valid_batch[5][0]
                last_city = val_city

                meta_v = city_meta_cache[val_city]
                if meta_v.device != device:
                    meta_v = meta_v.to(device, non_blocking=True)
                meta_v = meta_v.unsqueeze(0).expand(x_val.size(0), -1)  # (B,47)

                vocab_v = vocab_cache[val_city]
                x_idx_v = x_val.long()
                poi_v = gather_poi(vocab_v, x_idx_v)
                vocab_v_for_model = vocab_v if vocab_on_gpu else vocab_v.to(device, non_blocking=True)

                out_v = model(x_val, poi_v, ts_v, dow_v, vocab_v_for_model,
                              device, y_val, ts_next_v, city_meta=meta_v)

                c, t = compute_top1_acc(out_v, y_val)
                correct_local += c
                total_local += t

            correct_t = torch.tensor(float(correct_local), device=device, dtype=torch.float32)
            total_t   = torch.tensor(float(total_local), device=device, dtype=torch.float32)
            dist.all_reduce(correct_t, op=dist.ReduceOp.SUM)
            dist.all_reduce(total_t, op=dist.ReduceOp.SUM)
            acc = (correct_t / total_t).item() if total_t.item() > 0 else 0.0

            val_accs[last_city] = acc

            if rank == 0:
                with open(os.path.join(logs_dir, f"val_{last_city}.tsv"), "a") as f:
                    f.write(f"{epoch_no}\t{global_step}\tNA\t{acc:.6f}\n")

                if acc > best_city_acc.get(last_city, -1.0) + 1e-6:
                    best_city_acc[last_city] = acc
                    torch.save(model.module.state_dict(), os.path.join(ckpt_dir, f"best_{last_city}.pth"))

    overall_acc = float(sum(val_accs.values()) / len(val_accs)) if val_accs else 0.0
    overall_acc_t = torch.tensor(overall_acc, device=device, dtype=torch.float32)
    dist.all_reduce(overall_acc_t, op=dist.ReduceOp.SUM)
    overall_acc_t /= dist.get_world_size()
    overall_acc = overall_acc_t.item()

    improved = overall_acc > best_overall_acc + 1e-6
    if improved:
        best_overall_acc = overall_acc
        if rank == 0:
            torch.save(model.module.state_dict(), os.path.join(ckpt_dir, "best_overall_acc.pth"))

    if rank == 0:
        with open(os.path.join(logs_dir, "val_overall.tsv"), "a") as f:
            f.write(f"{epoch_no}\t{global_step}\tNA\t{overall_acc:.6f}\n")
        torch.save(model.module.state_dict(), os.path.join(ckpt_dir, "last.pth"))

    model.train()
    return val_accs, overall_acc, best_city_acc, best_overall_acc, improved


def train_stop_ddp(model, train_loader, valid_loaders, log_dir, lr, epoch,
                   valid_step_interval, device, citys, patience=5,
                   vocab_root=None, all_cities=None,
                   vocab_on_gpu=True, city_meta_root=None, city_meta_on_gpu=True):

    rank = dist.get_rank()

    # ---------------- dirs ----------------
    logs_dir = os.path.join(log_dir, "logs")
    ckpt_dir = os.path.join(log_dir, "ckpt")
    if rank == 0:
        os.makedirs(logs_dir, exist_ok=True)
        os.makedirs(ckpt_dir, exist_ok=True)

        with open(os.path.join(logs_dir, "train.tsv"), "w") as f:
            f.write("epoch\tstep\tloss\n")

        for c in citys:
            with open(os.path.join(logs_dir, f"val_{c}.tsv"), "w") as f:
                f.write("epoch\tstep\tloss\tacc\n")

        # overall：loss_mean + acc_mean
        with open(os.path.join(logs_dir, "val_overall.tsv"), "w") as f:
            f.write("epoch\tstep\tloss_mean\tacc_mean\n")

    dist.barrier()

    # ---------------- optimizer & scheduler ----------------
    optimizer = model.module.configure_optimizers(weight_decay=0.1, learning_rate=lr)

    # warmup + cosine decay (per-step)
    total_steps = epoch * len(train_loader)
    warmup_steps = min(2000, max(1, int(0.05 * total_steps)))
    min_lr = 1e-6
    min_lr_ratio = min_lr / lr

    if total_steps <= warmup_steps:
        warmup_steps = max(1, total_steps - 1)

    def lr_lambda(step: int):
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    lr_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    # ---------------- MoE aux weight schedule ----------------
    aux_warm_frac = 0.2
    aux_lam_start = 1.0
    aux_lam_end   = 0.1

    def aux_lambda(step: int):
        s = step - 1
        warm_steps = int(total_steps * aux_warm_frac)
        warm_steps = max(1, warm_steps)

        if s < warm_steps:
            return aux_lam_start

        t = (s - warm_steps) / float(max(1, total_steps - warm_steps))
        return aux_lam_end + (aux_lam_start - aux_lam_end) * (1.0 - t)

    # ---------------- best trackers ----------------
    # best_valid_loss_dict = {c: 1e10 for c in citys}
    # patience_counter_dict = {c: 0 for c in citys}
    best_city_acc = {c: -1.0 for c in citys}
    best_overall_acc = -1.0
    patience_overall = 0
    early_stop = False

    # ---------------- vocab cache preload ----------------
    if vocab_root is None:
        raise ValueError("vocab_root is None. Pass vocab_root={data_root}/location_feature")
    if all_cities is None:
        all_cities = citys

    all_city_set = sorted(set(all_cities) | set(citys))
    vocab_cache = {}
    for c in all_city_set:
        path = os.path.join(vocab_root, f"{c}_vocab.npy")
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing vocab file: {path}")

        v = np.load(path)
        v = np.pad(v, ((2, 0), (0, 0)), mode="constant", constant_values=0)
        vt = torch.from_numpy(v).to(torch.float32)
        if vocab_on_gpu:
            vt = vt.to(device)
        vocab_cache[c] = vt

    if rank == 0:
        place = "GPU" if vocab_on_gpu else "CPU"
        print(f"[vocab_cache] loaded {len(vocab_cache)} cities from {vocab_root} ({place})")


    # ---------------- city_meta cache preload (per-city files) ----------------
    if city_meta_root is None:
        raise ValueError("city_meta_root is None. Set it to <month_root>/city_meta (contains *_meta.npy).")

    if not os.path.isdir(city_meta_root):
        raise FileNotFoundError(f"city_meta_root not found: {city_meta_root}")

    meta_files = sorted(glob.glob(os.path.join(city_meta_root, "*_meta.npy")))
    if len(meta_files) == 0:
        raise FileNotFoundError(f"No *_meta.npy found under: {city_meta_root}")

    city_meta_cache = {}
    for fp in meta_files:
        base = os.path.basename(fp)
        # "Atlanta_meta.npy" -> "Atlanta"
        if not base.endswith("_meta.npy"):
            continue
        city_name = base[:-len("_meta.npy")]

        arr = np.load(fp)
        arr = np.asarray(arr)
        arr = arr.squeeze()

        if arr.ndim != 1:
            raise ValueError(f"Bad meta shape for {fp}: {arr.shape}, expected (47,)")
        if arr.shape[0] != 47:
            raise ValueError(f"Bad meta dim for {fp}: {arr.shape[0]}, expected 47")

        t = torch.from_numpy(arr).to(torch.float32)
        if city_meta_on_gpu:
            t = t.to(device, non_blocking=True)
        city_meta_cache[city_name] = t

    missing = [c for c in all_city_set if c not in city_meta_cache]
    if missing:
        raise KeyError(
            f"Missing meta for {len(missing)} cities, e.g. {missing[:5]}. "
            f"Check naming: dataset city string must match <city>_meta.npy"
        )

    if rank == 0:
        place = "GPU" if city_meta_on_gpu else "CPU"
        print(f"[city_meta_cache] loaded {len(city_meta_cache)} cities from {city_meta_root} ({place})")

    # ---------------- train loop ----------------
    global_step = 0
    last_lr_str = "NA"

    for epoch_no in range(epoch):
        # train_loader.sampler.set_epoch(epoch_no)
        train_loader.batch_sampler.set_epoch(epoch_no)

        model.train()
        avg_loss = 0.0

        with tqdm(train_loader, mininterval=5.0, maxinterval=50.0, disable=(rank != 0)) as it:
            for batch_no, train_batch in enumerate(it, start=1):
                global_step += 1

                x_train = train_batch[0].to(device, non_blocking=True)
                y_train = train_batch[1].to(device, non_blocking=True)
                ts      = train_batch[2].to(device, non_blocking=True)
                dow     = train_batch[3].to(device, non_blocking=True)
                ts_next = train_batch[4].to(device, non_blocking=True)
                train_city = train_batch[5][0]

                meta = city_meta_cache[train_city]
                if meta.device != x_train.device:
                    meta = meta.to(x_train.device, non_blocking=True)
                meta = meta.unsqueeze(0).expand(x_train.size(0), -1)  # (B,47)


                vocab = vocab_cache[train_city]
                x_idx = x_train.long()
                poi = gather_poi(vocab, x_idx)

                vocab_for_model = vocab if vocab_on_gpu else vocab.to(device, non_blocking=True)

                # output = model(x_train, poi, ts, dow, vocab_for_model, device, y_train, ts_next)
                output = model(x_train, poi, ts, dow, vocab_for_model, device, y_train, ts_next, city_meta=meta)

                aux = output.get("aux_loss", None)

                task = None
                loss_loc = output.get("loss_loc", None)
                loss_time = output.get("loss_time", None)

                if (loss_loc is not None) or (loss_time is not None):
                    task = 0.0
                    if loss_loc is not None:
                        task = task + loss_loc
                    if loss_time is not None:
                        task = task + loss_time
                else:
                    task = output["loss"]

                if aux is None:
                    loss = task
                else:
                    lam = aux_lambda(global_step)
                    aux_norm = aux / model.module.config.n_layer
                    loss = task + lam * aux_norm

                optimizer.zero_grad(set_to_none=True)

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

                optimizer.step()
                lr_scheduler.step()


                avg_loss += loss.item()
                loss_avg = avg_loss / batch_no

                if rank == 0:
                    with open(os.path.join(logs_dir, "train.tsv"), "a") as f:
                        f.write(f"{epoch_no}\t{global_step}\t{loss_avg:.6f}\n")

                    if global_step % 20 == 0:
                        last_lr_str = f"{optimizer.param_groups[0]['lr']:.2e}"
                    it.set_postfix(
                        ordered_dict={"loss": loss_avg, "lr": last_lr_str, "epoch": epoch_no},
                        refresh=False
                    )
        # ===== epoch end validation (once per epoch) =====
        if valid_loaders is not None:
            val_accs, overall_acc, best_city_acc, best_overall_acc, improved = validate_epoch_ddp(
                model=model,
                valid_loaders=valid_loaders,
                device=device,
                vocab_cache=vocab_cache,
                vocab_on_gpu=vocab_on_gpu,
                city_meta_cache=city_meta_cache,
                logs_dir=logs_dir,
                ckpt_dir=ckpt_dir,
                epoch_no=epoch_no,
                global_step=global_step,
                best_city_acc=best_city_acc,
                best_overall_acc=best_overall_acc,
                rank=rank,
            )

            if improved:
                patience_overall = 0
                if rank == 0:
                    print(f"\n[best_overall_acc] {best_overall_acc:.6f} at epoch {epoch_no}, step {global_step}")
            else:
                patience_overall += 1

            stop_local = 1 if (patience_overall >= patience) else 0
            stop_t = torch.tensor(stop_local, device=device, dtype=torch.int32)
            dist.all_reduce(stop_t, op=dist.ReduceOp.MAX)
            if stop_t.item() == 1:
                if rank == 0:
                    print(f"\n[early_stop] overall acc patience reached at epoch {epoch_no}")
                early_stop = True

        if early_stop:
            break

# ---------------- final test stage (per-city topk + ddp reduce + summary) ----------------
TOPKS = (1, 3, 5, 10)

def _select_ckpt_path(ckpt_dir: str) -> str:
    cand = [
        os.path.join(ckpt_dir, "best_overall_acc.pth"),
        os.path.join(ckpt_dir, "last.pth"),
    ]
    for p in cand:
        if os.path.exists(p):
            return p
    pts = sorted(glob.glob(os.path.join(ckpt_dir, "*.pth")))
    if pts:
        return pts[-1]
    raise FileNotFoundError(f"No checkpoint found under: {ckpt_dir}")

def compute_topk_stats(logits: torch.Tensor, y_true: torch.Tensor, ks=TOPKS, ignore_index=0):
    """ """
    if logits.dim() == 2:
        logits = logits.unsqueeze(1)          # (B,1,V)
    if y_true.dim() == 1:
        y_true = y_true.unsqueeze(1)          # (B,1)

    mask = (y_true != ignore_index) & (y_true != -100)
    total = int(mask.sum().item())
    if total == 0:
        return {k: 0 for k in ks}, 0

    max_k = int(max(ks))
    topk = torch.topk(logits, k=max_k, dim=-1).indices   # (B,T,max_k)
    y_exp = y_true.unsqueeze(-1)                         # (B,T,1)

    correct = {}
    for k in ks:
        hit = (topk[..., :k] == y_exp).any(dim=-1) & mask
        correct[k] = int(hit.sum().item())
    return correct, total

def _stats_to_acc(correct_dict, total: int):
    out = {"total": int(total)}
    for k, c in correct_dict.items():
        out[f"top{k}"] = (float(c) / float(total)) if total > 0 else 0.0
    return out

def test_epoch_ddp(
    model,
    test_loaders,
    device,
    log_dir,
    citys,
    vocab_root,
    city_meta_root,
    all_cities=None,
    vocab_on_gpu=True,
    city_meta_on_gpu=True,
):
    """ """
    rank = dist.get_rank()
    logs_dir = os.path.join(log_dir, "logs")
    ckpt_dir = os.path.join(log_dir, "ckpt")

    if rank == 0:
        os.makedirs(logs_dir, exist_ok=True)
        with open(os.path.join(logs_dir, "test.tsv"), "w") as f:
            f.write("city\ttotal\tloc@1\tloc@3\tloc@5\tloc@10\n")

    ckpt_path = _select_ckpt_path(ckpt_dir)
    state_dict = torch.load(ckpt_path, map_location="cpu")
    if hasattr(model, "module"):
        model.module.load_state_dict(state_dict, strict=True)
    else:
        model.load_state_dict(state_dict, strict=True)

    if dist.is_available() and dist.is_initialized():
        dist.barrier()

    if all_cities is None:
        all_cities = citys
    all_city_set = sorted(set(all_cities) | set(citys))
    vocab_cache = {}
    for c in all_city_set:
        path = os.path.join(vocab_root, f"{c}_vocab.npy")
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing vocab file: {path}")
        v = np.load(path)
        v = np.pad(v, ((2, 0), (0, 0)), mode="constant", constant_values=0)
        vt = torch.from_numpy(v).to(torch.float32)
        if vocab_on_gpu:
            vt = vt.to(device)
        vocab_cache[c] = vt

    if not os.path.isdir(city_meta_root):
        raise FileNotFoundError(f"city_meta_root not found: {city_meta_root}")
    meta_files = sorted(glob.glob(os.path.join(city_meta_root, "*_meta.npy")))
    if len(meta_files) == 0:
        raise FileNotFoundError(f"No *_meta.npy found under: {city_meta_root}")

    city_meta_cache = {}
    for fp in meta_files:
        base = os.path.basename(fp)
        if not base.endswith("_meta.npy"):
            continue
        city_name = base[:-len("_meta.npy")]
        arr = np.load(fp).squeeze()
        if arr.ndim != 1 or arr.shape[0] != 47:
            raise ValueError(f"Bad meta shape for {fp}: {arr.shape}, expected (47,)")
        mt = torch.from_numpy(arr.astype(np.float32))
        if city_meta_on_gpu:
            mt = mt.to(device)
        city_meta_cache[city_name] = mt

    model.eval()
    test_per_city = {}
    overall_correct = {k: 0 for k in TOPKS}
    overall_total = 0

    with torch.no_grad():
        for loader in test_loaders:
            city_name = None
            correct_local = {k: 0 for k in TOPKS}
            total_local = 0

            for batch in loader:
                x = batch[0].to(device, non_blocking=True)
                y = batch[1].to(device, non_blocking=True)
                ts = batch[2].to(device, non_blocking=True)
                dow = batch[3].to(device, non_blocking=True)
                target_time = batch[4].to(device, non_blocking=True)
                city = batch[5][0]
                city_name = city

                meta = city_meta_cache[city]
                if meta.device != device:
                    meta = meta.to(device, non_blocking=True)
                meta = meta.unsqueeze(0).expand(x.size(0), -1)  # (B,47)

                vocab = vocab_cache[city]
                poi = gather_poi(vocab, x.long())
                vocab_for_model = vocab if vocab_on_gpu else vocab.to(device, non_blocking=True)

                out = model(x, poi, ts, dow, vocab_for_model, device, y, target_time, city_meta=meta)
                logits = _extract_logits(out)
                if logits is None:
                    raise RuntimeError(f"Model output missing logits in test. keys={list(out.keys())}")

                c, t = compute_topk_stats(logits, y, ks=TOPKS, ignore_index=0)
                for k in TOPKS:
                    correct_local[k] += int(c[k])
                total_local += int(t)

            # DDP reduce
            correct_global = {}
            for k in TOPKS:
                ct = torch.tensor(float(correct_local[k]), device=device)
                dist.all_reduce(ct, op=dist.ReduceOp.SUM)
                correct_global[k] = int(ct.item())

            total_t = torch.tensor(float(total_local), device=device)
            dist.all_reduce(total_t, op=dist.ReduceOp.SUM)
            total_global = int(total_t.item())

            if city_name is None:
                continue

            if rank == 0:
                acc = _stats_to_acc(correct_global, total_global)
                test_per_city[city_name] = {"loc_acc": acc}
                with open(os.path.join(logs_dir, "test.tsv"), "a") as f:
                    f.write(
                        f"{city_name}\t{acc['total']}\t"
                        f"{acc['top1']:.6f}\t{acc['top3']:.6f}\t{acc['top5']:.6f}\t{acc['top10']:.6f}\n"
                    )

            for k in TOPKS:
                overall_correct[k] += correct_global[k]
            overall_total += total_global

    overall_acc = _stats_to_acc(overall_correct, overall_total)
    summary = {
        "ckpt_path": ckpt_path,
        "test_overall_loc_acc": overall_acc,
        "test_per_city": test_per_city,
    }

    if rank == 0:
        out_path = os.path.join(logs_dir, "test_summary.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        print(f"[test] ckpt={ckpt_path}")
        print(f"[test] overall loc@1/3/5/10 = "
              f"{overall_acc['top1']:.4f}/{overall_acc['top3']:.4f}/{overall_acc['top5']:.4f}/{overall_acc['top10']:.4f} "
              f"(total={overall_acc['total']})")
        print(f"[test_summary] {out_path}")

    model.train()
    return summary


def train_tune(model, train_loader, valid_loaders, log_dir, lr, epoch, valid_step_interval, device, citys, patience=10):
    #dist.init_process_group(backend='nccl')
    # model = DDP(model, device_ids=[device], output_device=device)

    if dist.get_rank() == 0:
        log_file_train = os.path.join(log_dir, f"log_train.txt")
        with open(log_file_train, "w") as f:
            pass

    optimizer = model.module.configure_optimizers(weight_decay=0.1, learning_rate=lr)

    p1 = int(0.4 * epoch)
    p2 = int(0.6 * epoch)
    p3 = int(0.9 * epoch)
    lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=[p1, p2, p3], gamma=0.4
    )

    best_valid_loss_dict = {}
    patience_counter_dict = {}
    for city in citys:
        best_valid_loss_dict[f'{city}'] = 1e10
        patience_counter_dict[f'{city}'] = 0
        if dist.get_rank() == 0:
            log_file_val = os.path.join(log_dir, f"log_val_{city}.txt")
            with open(log_file_val, "w") as f:
                pass

    for epoch_no in range(epoch):
        train_loader.sampler.set_epoch(epoch_no)
        avg_loss = 0
        model.train()
        with tqdm(train_loader, mininterval=5.0, maxinterval=50.0, disable=dist.get_rank() != 0) as it:
            for batch_no, train_batch in enumerate(it, start=1):
                optimizer.zero_grad()
                x_train = train_batch[0]
                y_train = train_batch[1]
                ts = train_batch[2]
                dow = train_batch[3]
                stay_time = train_batch[4]
                train_city = train_batch[5][0]
                vocab = np.load(f'./location_feature/vocab_{train_city}.npy')
                vocab = np.pad(vocab, ((2,0), (0, 0)), mode='constant', constant_values=0)
                vocab = torch.from_numpy(vocab)
                vocab = vocab.to(torch.float32)
                poi = np.take(vocab, x_train, axis=0)
                output = model(x_train,poi, ts, dow, vocab, device, y_train, stay_time)
                loss = output['loss']
                loss.backward()
                avg_loss += loss.item()
                loss_avg = avg_loss / batch_no
                optimizer.step()
                if dist.get_rank() == 0:
                    with open(log_file_train, "a") as f:
                        f.write(f"{epoch_no}\t{batch_no}\t train \t{loss_avg:.6f}\n")
                    it.set_postfix(
                        ordered_dict={
                            "avg_epoch_loss": loss_avg,
                            "epoch": epoch_no,
                        },
                        refresh=False,
                    )

                if valid_loaders is not None and (batch_no + 1) % valid_step_interval == 0:
                    model.eval()
                    with torch.no_grad():
                        for valid_loader in valid_loaders:
                            avg_loss_valid = 0
                            with tqdm(valid_loader, mininterval=5.0, maxinterval=50.0, disable=dist.get_rank() != 0) as it:
                                for batch_no_val, valid_batch in enumerate(it, start=1):
                                    x_val = valid_batch[0]
                                    y_val = valid_batch[1]
                                    ts = valid_batch[2]
                                    dow = valid_batch[3]
                                    stay_time = valid_batch[4]
                                    val_city = valid_batch[5][0]
                                    vocab = np.load(f'./location_feature/vocab_{val_city}.npy')
                                    vocab = np.pad(vocab, ((2, 0), (0, 0)), mode='constant', constant_values=0)
                                    vocab = torch.from_numpy(vocab)
                                    vocab = vocab.to(torch.float32)
                                    poi = np.take(vocab,x_val,axis=0)
                                    output = model(x_val, poi,ts, dow, vocab, device, y_val, stay_time)
                                    loss = output['loss']
                                    avg_loss_valid += loss.item()
                                    loss_avg_valid = avg_loss_valid / batch_no_val
                                    if dist.get_rank() == 0:
                                        it.set_postfix(
                                            ordered_dict={
                                                "valid_avg_loss": loss_avg_valid,
                                                "epoch": epoch_no,
                                            },
                                            refresh=False,
                                        )
                                loss_avg_valid = torch.tensor(loss_avg_valid, device=device)
                                dist.all_reduce(loss_avg_valid, op=dist.ReduceOp.SUM)
                                loss_avg_valid /= dist.get_world_size()
                                if dist.get_rank() == 0:
                                    log_file_val = os.path.join(log_dir, f"log_val_{val_city}.txt")
                                    with open(log_file_val, "a") as f:
                                        f.write(f"{epoch_no}\t{batch_no}\t val \t{loss_avg_valid.item():.6f}\n")

                                    if best_valid_loss_dict[f'{val_city}'] > loss_avg_valid.item():
                                        output_path = log_dir + f"/model_{val_city}.pth"
                                        torch.save(model.module.state_dict(), output_path)
                                        best_valid_loss_dict[f'{val_city}'] = loss_avg_valid.item()
                                        patience_counter_dict[f'{val_city}'] = 0  # Reset patience counter
                                        print(
                                            "\n best loss is updated to ",
                                            loss_avg_valid.item() ,
                                            "at",
                                            epoch_no, val_city
                                        )
                                    else:
                                        patience_counter_dict[f'{val_city}'] += 1
                                        if all(value >= patience for value in patience_counter_dict.values()) and epoch_no>19:
                                            print(f"\n Early stopping triggered for {val_city} at epoch {epoch_no}")

                                            return  # Stop training

        lr_scheduler.step()
