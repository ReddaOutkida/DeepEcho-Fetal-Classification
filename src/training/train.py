"""Reproducible training script for 6-class fetal ultrasound plane classification."""

import argparse
import hashlib
import json
import platform
import random
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # Allow direct script execution.

import numpy as np
import pandas as pd
import sklearn
import torch
import torch.nn as nn
import torchvision
from torch.utils.data import DataLoader, Subset

from src.data.dataset import CLASSES, FetalPlanesDataset, make_generator, seed_worker
from src.evaluation.metrics import compute_metrics
from src.models.factory import build_model, count_params


def parse_args() -> argparse.Namespace:
    """Parse training CLI arguments (lr, weight-decay, and epochs are untuned starting points)."""
    p = argparse.ArgumentParser(description="Train fetal plane classifier (train/val only).")
    p.add_argument("--model", default="efficientnet_b0", choices=["efficientnet_b0", "densenet121"])
    p.add_argument("--epochs", type=int, default=15, help="Number of epochs (15 is an untuned starting point).")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4, help="Learning rate (3e-4 is an untuned starting point).")
    p.add_argument("--weight-decay", type=float, default=1e-4, help="Weight decay (1e-4 is an untuned starting point).")
    p.add_argument("--patience", type=int, default=5, help="Early stopping patience (0 disables).")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--class-weights", action="store_true")
    p.add_argument("--hflip", action="store_true")
    p.add_argument("--crop-scale-min", type=float, default=0.8)
    p.add_argument("--no-aug", action="store_true")
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--subset", type=int, default=None, help="Stratified subset size: N train and N//2 val.")
    p.add_argument("--run-name", required=True)
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--split-csv", type=Path, default=Path("results/split/split.csv"))
    p.add_argument("--cache-path", type=Path, default=Path("data/processed/cache_240x336.npy"))
    p.add_argument("--weights-json", type=Path, default=Path("results/split/class_weights.json"))
    return p.parse_args()


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs (bit-exact GPU determinism is not guaranteed across kernels)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def make_stratified_subset_indices(labels: list[int], n_samples: int, seed: int) -> list[int]:
    """Sample n_samples indices as equally across classes as possible."""
    rng = np.random.default_rng(seed)
    k = len(CLASSES)
    per_cls = {c: np.flatnonzero(np.array(labels) == c) for c in range(k)}
    base, rem = divmod(n_samples, k)
    chosen = []
    for c in range(k):
        want = min(base + (1 if c < rem else 0), len(per_cls[c]))
        chosen.extend(rng.choice(per_cls[c], size=want, replace=False).tolist())
    return sorted(chosen)


def get_git_state() -> tuple[str | None, bool | None]:
    """Return (HEAD hash, is_dirty) or (None, None) if git metadata is unavailable."""
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        commit = None
    try:
        # Ignore untracked files so the run output directory created at runtime does not mark the repo dirty.
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True, check=True).stdout.strip())
    except Exception:
        dirty = None
    return commit, dirty


def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device) -> tuple[float, dict]:
    """Evaluate loss and classification metrics on validation loader."""
    model.eval()
    total_loss, n_items = 0.0, 0
    y_true, y_pred = [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            total_loss += float(criterion(logits, yb).item()) * xb.size(0)
            n_items += xb.size(0)
            y_true.extend(yb.cpu().tolist())
            y_pred.extend(logits.argmax(dim=1).cpu().tolist())
    return total_loss / n_items, compute_metrics(y_true, y_pred, CLASSES)


def train_one_epoch(
    model: nn.Module, loader: DataLoader, criterion: nn.Module, optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler | None, device: torch.device, use_amp: bool,
) -> tuple[float, float, float]:
    """Train one epoch and return (loss, acc, img_per_s excluding warmup batches)."""
    model.train()
    total_loss, correct, n_items = 0.0, 0, 0
    warmup_batches = 5 if len(loader) > 5 else (1 if len(loader) > 1 else 0)
    t_measure, measured_imgs = None, 0
    for b_idx, (xb, yb) in enumerate(loader):
        if b_idx == warmup_batches:
            t_measure = time.perf_counter()
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(xb)
            loss = criterion(logits, yb)
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        bs = xb.size(0)
        total_loss += float(loss.item()) * bs
        correct += int((logits.argmax(dim=1) == yb).sum().item())
        n_items += bs
        if b_idx >= warmup_batches:
            measured_imgs += bs
    dt = max(time.perf_counter() - t_measure, 1e-9)
    return total_loss / n_items, correct / n_items, measured_imgs / dt


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    cache_sha256 = hashlib.sha256(args.cache_path.read_bytes()).hexdigest()
    split_sha256 = hashlib.sha256(args.split_csv.read_bytes()).hexdigest()

    # Load ONLY train and val splits; never touch test during training/tuning.
    train_base = FetalPlanesDataset("train", args.split_csv, args.cache_path, train=True, hflip=args.hflip, crop_scale_min=args.crop_scale_min, augment=not args.no_aug)
    val_base = FetalPlanesDataset("val", args.split_csv, args.cache_path, train=False)
    assert set(pd.read_csv(args.split_csv).iloc[train_base.indices]["split"].unique()) == {"train"}
    assert set(pd.read_csv(args.split_csv).iloc[val_base.indices]["split"].unique()) == {"val"}

    train_ds = Subset(train_base, make_stratified_subset_indices(train_base.labels, args.subset, args.seed)) if args.subset else train_base
    val_ds = Subset(val_base, make_stratified_subset_indices(val_base.labels, args.subset // 2, args.seed)) if args.subset else val_base

    nw = args.num_workers
    pin_mem = device.type == "cuda"
    persist = nw > 0
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=nw, worker_init_fn=seed_worker if nw > 0 else None, generator=make_generator(args.seed), pin_memory=pin_mem, persistent_workers=persist)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=nw, worker_init_fn=seed_worker if nw > 0 else None, pin_memory=pin_mem, persistent_workers=persist)

    model = build_model(args.model, num_classes=len(CLASSES), pretrained=not args.no_pretrained).to(device)
    param_counts = count_params(model)
    weights = None
    if args.class_weights:
        w_map = json.loads(args.weights_json.read_text(encoding="utf-8"))["weights"]
        weights = torch.tensor([w_map[c] for c in CLASSES], dtype=torch.float32, device=device)

    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    run_dir, ckpt_dir = Path("results/runs") / args.run_name, Path("models") / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    best_f1, best_epoch, best_metrics, no_improve = -1.0, 0, {}, 0
    history = []
    t_total = time.perf_counter()
    serialized_args = {k: v.as_posix() if isinstance(v, Path) else v for k, v in vars(args).items()}

    for epoch in range(1, args.epochs + 1):
        t_ep = time.perf_counter()
        lr_now = optimizer.param_groups[0]["lr"]
        tr_loss, tr_acc, tr_ips = train_one_epoch(model, train_loader, criterion, optimizer, scaler, device, use_amp)
        va_loss, va_m = evaluate(model, val_loader, criterion, device)
        scheduler.step()
        ep_sec = time.perf_counter() - t_ep

        row = {"epoch": epoch, "lr": lr_now, "train_loss": round(tr_loss, 6), "train_acc": round(tr_acc, 6), "val_loss": round(va_loss, 6), "val_macro_f1": round(va_m["macro_f1"], 6), "val_balanced_acc": round(va_m["balanced_accuracy"], 6), "val_acc": round(va_m["accuracy"], 6)}
        for c in CLASSES:
            row[f"val_recall_{c.replace(' ', '_')}"] = round(va_m["per_class"][c]["recall"], 6)
        row["epoch_seconds"], row["train_img_per_s"] = round(ep_sec, 3), round(tr_ips, 2)
        history.append(row)
        pd.DataFrame(history).to_csv(run_dir / "epochs.csv", index=False, lineterminator="\n")
        print(f"Epoch {epoch:02d}/{args.epochs:02d} | lr={lr_now:.2e} | tr_loss={tr_loss:.4f} tr_acc={tr_acc:.4f} | va_loss={va_loss:.4f} va_f1={va_m['macro_f1']:.4f} | {ep_sec:.2f}s ({tr_ips:.1f} img/s)")

        payload = {"model_state_dict": model.state_dict(), "classes": CLASSES, "args": serialized_args}
        torch.save(payload, ckpt_dir / "last.pt")
        if va_m["macro_f1"] > best_f1:
            best_f1, best_epoch, best_metrics, no_improve = va_m["macro_f1"], epoch, va_m, 0
            torch.save(payload, ckpt_dir / "best.pt")
        else:
            no_improve += 1
            if args.patience > 0 and no_improve >= args.patience:
                print(f"Early stopping triggered at epoch {epoch} (patience={args.patience}).")
                break

    git_commit, git_dirty = get_git_state()
    cfg = {
        "args": serialized_args,
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if use_amp else None,
        "param_counts": param_counts,
        "cache_sha256": cache_sha256,
        "split_sha256": split_sha256,
        "best_epoch": best_epoch,
        "best_val_metrics": best_metrics,
        "total_training_seconds": round(time.perf_counter() - t_total, 3),
    }
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    print(f"Finished {args.run_name}: best_epoch={best_epoch}, best_val_macro_f1={best_f1:.6f}")


if __name__ == "__main__":
    main()
