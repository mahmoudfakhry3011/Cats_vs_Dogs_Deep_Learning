"""Train VGG16 with feature-extraction transfer learning on Cats vs Dogs.

Preserved from the original script:
  * ImageNet-pretrained VGG16 (VGG16_Weights.IMAGENET1K_V1), conv features FROZEN
  * new classifier: 512*7*7 -> 256 -> ReLU -> Dropout(0.5) -> 2
  * input 224x224, horizontal-flip augmentation, ImageNet normalization
  * 5 epochs, Adam lr=0.001, CrossEntropyLoss
Changed for the 2 GB MX450 GPU: batch size 16 -> 4 (with automatic OOM halving).
Added: D: paths, best + last checkpointing, resume, JSON history/meta, skip-if-valid,
OOM handling, and a forward-pass sanity check.
"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime, timezone

import config as cfg  # noqa: E402  (import first: sets TORCH_HOME on D: and creates folders)
import torch
import torch.nn as nn
import torchvision
from torchvision import datasets

MODEL_KEY = "vgg16"
DISPLAY_NAME = "VGG16 (transfer learning)"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train VGG16 (feature extraction) on Cats vs Dogs")
    parser.add_argument("--epochs", type=int, default=cfg.VGG_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=cfg.VGG_BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=cfg.LEARNING_RATE)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--force", action="store_true", help="retrain even if a valid checkpoint exists")
    parser.add_argument("--resume", action="store_true", help="resume from vgg_last.pth if present")
    parser.add_argument("--cpu", action="store_true", help="force CPU execution")
    return parser.parse_args()


def existing_run_is_valid() -> bool:
    """True when a loadable best checkpoint and a non-empty history already exist."""
    if not (cfg.VGG_CHECKPOINT.exists() and cfg.VGG_HISTORY.exists()):
        return False
    try:
        state = torch.load(cfg.VGG_CHECKPOINT, map_location="cpu", weights_only=True)
        probe = cfg.build_vgg16(pretrained=False, freeze_features=True)
        probe.load_state_dict(state, strict=True)
        history = cfg.load_json(cfg.VGG_HISTORY)
        for key in cfg.HISTORY_KEYS:
            if key not in history or len(history[key]) == 0:
                raise ValueError(f"history has no '{key}' entries")
        return True
    except Exception as exc:
        print(f"[check] existing VGG16 checkpoint/history is unusable: {type(exc).__name__}: {exc}", flush=True)
        return False


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    run_loss, run_correct, run_total = 0.0, 0, 0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        run_loss += loss.item() * images.size(0)
        run_correct += (outputs.argmax(1) == labels).sum().item()
        run_total += images.size(0)
    return run_loss / run_total, run_correct / run_total


def validate(model, dataset, batch_size, criterion, device, num_workers):
    """Validation pass; halves the batch size and retries if CUDA runs out of memory."""
    while True:
        loader = cfg.make_loader(dataset, batch_size, shuffle=False, num_workers=num_workers, device=device)
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        try:
            with torch.no_grad():
                for images, labels in loader:
                    images = images.to(device, non_blocking=True)
                    labels = labels.to(device, non_blocking=True)
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                    val_loss += loss.item() * images.size(0)
                    val_correct += (outputs.argmax(1) == labels).sum().item()
                    val_total += images.size(0)
            return val_loss / val_total, val_correct / val_total
        except Exception as exc:
            if not cfg.is_oom_error(exc) or batch_size <= 1:
                raise
            del loader
            cfg.cuda_cleanup()
            batch_size = max(1, batch_size // 2)
            print(f"[oom] validation batch size reduced to {batch_size}", flush=True)


def build_meta(epochs, batch_size, lr, best_acc, best_epoch, train_ds, val_ds, device, trainable_params, seed):
    return {
        "model": MODEL_KEY,
        "display_name": DISPLAY_NAME,
        "architecture": "torchvision vgg16 (frozen ImageNet features) + classifier 512*7*7->256->2, dropout 0.5",
        "transfer_learning": "feature extraction (model.features frozen, only classifier trained)",
        "pretrained_weights": "torchvision VGG16_Weights.IMAGENET1K_V1",
        "img_size": cfg.IMG_SIZE_VGG,
        "mean": cfg.VGG_MEAN,
        "std": cfg.VGG_STD,
        "class_to_idx": train_ds.class_to_idx,
        "classes": list(train_ds.classes),
        "epochs": epochs,
        "batch_size": batch_size,
        "trainable_params": trainable_params,
        "optimizer": "Adam",
        "lr": lr,
        "criterion": "CrossEntropyLoss",
        "seed": seed,
        "best_val_acc": best_acc,
        "best_epoch": best_epoch,
        "train_size": len(train_ds),
        "val_size": len(val_ds),
        "checkpoint": str(cfg.VGG_CHECKPOINT),
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "torch_home": str(cfg.TORCH_CACHE_DIR),
        "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def main() -> int:
    args = parse_args()
    cfg.set_seed(cfg.SEED)
    device = cfg.resolve_device(force_cpu=args.cpu)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    print("=" * 70, flush=True)
    print(f"{DISPLAY_NAME} - training", flush=True)
    print(f"device       : {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""), flush=True)
    print(f"torch        : {torch.__version__} | torchvision {torchvision.__version__}", flush=True)
    print(f"torch cache  : {torch.hub.get_dir()}", flush=True)
    print(f"checkpoint   : {cfg.VGG_CHECKPOINT}", flush=True)
    print(f"history      : {cfg.VGG_HISTORY}", flush=True)
    print("=" * 70, flush=True)

    if args.resume:
        print("[check] --resume given: resuming from last checkpoint if present (existing best checkpoint is not skipped)", flush=True)
    elif not args.force and existing_run_is_valid():
        history = cfg.load_json(cfg.VGG_HISTORY)
        best = max(history["val_acc"]) if history["val_acc"] else float("nan")
        print(f"[check] valid VGG16 checkpoint and history already exist (best val acc {best:.4f}).", flush=True)
        print("[check] skipping training. Use --force to retrain or --resume to continue an interrupted run.", flush=True)
        return 0

    train_dir = cfg.DATA_DIR / "train"
    val_dir = cfg.DATA_DIR / "val"
    for split_dir in (train_dir, val_dir):
        if not split_dir.is_dir():
            print(f"[error] missing dataset folder {split_dir}. Run prepare_data.py first.", flush=True)
            return 1

    train_ds = datasets.ImageFolder(str(train_dir), cfg.vgg_train_transform())
    val_ds = datasets.ImageFolder(str(val_dir), cfg.vgg_eval_transform())
    if train_ds.class_to_idx != val_ds.class_to_idx:
        raise RuntimeError(f"class order mismatch: train {train_ds.class_to_idx} vs val {val_ds.class_to_idx}")
    print(f"train: {len(train_ds)}  val: {len(val_ds)}  classes: {train_ds.classes}  class_to_idx: {train_ds.class_to_idx}", flush=True)

    # ImageNet-pretrained VGG16; weights are cached in D:\...\torch_cache\hub\checkpoints.
    print("[vgg] building VGG16 with ImageNet pretrained weights (may download ~528 MB to torch_cache on first run) ...", flush=True)
    model = cfg.build_vgg16(pretrained=True, freeze_features=True)
    model = model.to(device)

    if any(p.requires_grad for p in model.features.parameters()):
        raise RuntimeError("VGG16 feature extractor is not frozen")
    trainable = [p for p in model.parameters() if p.requires_grad]
    frozen = [p for p in model.parameters() if not p.requires_grad]
    trainable_count = sum(p.numel() for p in trainable)
    print(f"trainable params: {trainable_count} (frozen params: {sum(p.numel() for p in frozen)})", flush=True)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(trainable, lr=args.lr)

    # Forward-pass sanity check: (N, 3, 224, 224) -> (N, 2).
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            dummy = torch.zeros(2, 3, cfg.IMG_SIZE_VGG, cfg.IMG_SIZE_VGG, device=device)
            out = model(dummy)
        if tuple(out.shape) != (2, 2):
            raise RuntimeError(f"unexpected VGG16 output shape {tuple(out.shape)}")
        print(f"[check] forward pass ok: (2, 3, {cfg.IMG_SIZE_VGG}, {cfg.IMG_SIZE_VGG}) -> {tuple(out.shape)}", flush=True)
        del dummy, out
    finally:
        model.train(was_training)
        if device.type == "cuda":
            torch.cuda.empty_cache()

    history = {key: [] for key in cfg.HISTORY_KEYS}
    start_epoch, best_acc, best_epoch, saved_any = 0, 0.0, 0, False

    if args.resume and cfg.VGG_LAST_CHECKPOINT.exists():
        last = torch.load(cfg.VGG_LAST_CHECKPOINT, map_location=device, weights_only=False)  # trusted local file
        model.load_state_dict(last["model"])
        optimizer.load_state_dict(last["optimizer"])
        history = last["history"]
        start_epoch = int(last["epoch"])
        best_acc = float(last["best_acc"])
        best_epoch = int(last.get("best_epoch", 0))
        saved_any = cfg.VGG_CHECKPOINT.exists()
        print(f"[resume] loaded {cfg.VGG_LAST_CHECKPOINT.name}: continuing at epoch {start_epoch + 1}, best val acc {best_acc:.4f}", flush=True)
        if start_epoch >= args.epochs:
            print(f"[resume] already trained for {start_epoch} epochs (requested {args.epochs}); nothing to do.", flush=True)
            return 0

    batch_size = args.batch_size
    run_start = time.time()
    exit_code = 0
    try:
        for epoch in range(start_epoch, args.epochs):
            start = time.time()
            while True:
                train_dl = cfg.make_loader(train_ds, batch_size, shuffle=True, num_workers=args.num_workers, device=device)
                try:
                    train_loss, train_acc = train_one_epoch(model, train_dl, optimizer, criterion, device)
                    del train_dl
                    break
                except Exception as exc:
                    if not cfg.is_oom_error(exc) or batch_size <= 1:
                        raise
                    del train_dl
                    cfg.cuda_cleanup()
                    batch_size = max(1, batch_size // 2)
                    print(f"[oom] CUDA out of memory in epoch {epoch + 1}; retrying the epoch with batch size {batch_size}", flush=True)

            val_loss, val_acc = validate(model, val_ds, batch_size, criterion, device, args.num_workers)

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["train_acc"].append(train_acc)
            history["val_acc"].append(val_acc)

            improved = val_acc > best_acc or not saved_any
            if improved:
                best_acc = val_acc
                best_epoch = epoch + 1
                cfg.save_torch_atomic(model.state_dict(), cfg.VGG_CHECKPOINT)
                saved_any = True
                cfg.save_json_atomic(
                    cfg.VGG_META,
                    build_meta(args.epochs, batch_size, args.lr, best_acc, best_epoch, train_ds, val_ds, device, trainable_count, cfg.SEED),
                )
                # Keep GPU memory low on the 2 GB card: the checkpoint was written to disk.
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            cfg.save_json_atomic(cfg.VGG_HISTORY, history)
            cfg.save_torch_atomic(
                {
                    "epoch": epoch + 1,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "history": history,
                    "best_acc": best_acc,
                    "best_epoch": best_epoch,
                    "batch_size": batch_size,
                    "class_to_idx": train_ds.class_to_idx,
                },
                cfg.VGG_LAST_CHECKPOINT,
            )

            elapsed = time.time() - start
            print(
                f"epoch {epoch + 1} / {args.epochs}  "
                f"train_loss {train_loss:.4f}  train_acc {train_acc:.4f}  "
                f"val_loss {val_loss:.4f}  val_acc {val_acc:.4f}  "
                f"time {elapsed:.1f} s" + ("  *best*" if improved else ""),
                flush=True,
            )
    except KeyboardInterrupt:
        cfg.save_json_atomic(cfg.VGG_HISTORY, history)
        print("\n[interrupt] training interrupted; history saved. Use --resume to continue.", flush=True)
        exit_code = 130
    except Exception as exc:
        if cfg.is_oom_error(exc):
            print("[error] CUDA out of memory even at batch size 1. Try --cpu or close other GPU applications.", flush=True)
        raise
    finally:
        cfg.cuda_cleanup()

    if exit_code == 0:
        cfg.save_json_atomic(cfg.VGG_HISTORY, history)
        print(f"best val acc: {best_acc:.4f} (epoch {best_epoch})  total time: {(time.time() - run_start) / 60:.1f} min", flush=True)
        print(f"best checkpoint: {cfg.VGG_CHECKPOINT}", flush=True)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
