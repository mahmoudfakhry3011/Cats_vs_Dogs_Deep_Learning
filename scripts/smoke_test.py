"""Environment, CUDA and model forward-pass smoke test.

Run before training:
    D:\\Cats_vs_Dogs_storage\\.venv\\Scripts\\python.exe scripts\\smoke_test.py
"""
from __future__ import annotations

import sys

import config as cfg  # noqa: E402  (import first: sets TORCH_HOME on D:)
import torch
import torch.nn as nn
import torchvision
from torchvision import datasets


def cuda_checks() -> None:
    print(f"torch.version.cuda : {torch.version.cuda}")
    print(f"cudnn version      : {torch.backends.cudnn.version()}")
    if not torch.cuda.is_available():
        print("CUDA               : NOT available (CPU fallback will be used)")
        return
    props = torch.cuda.get_device_properties(0)
    print(f"CUDA               : available -> {props.name} ({props.total_memory / 1024**2:.0f} MiB, cc {props.major}.{props.minor})")

    a = torch.randn(512, 512, device="cuda")
    b = torch.randn(512, 512, device="cuda")
    for _ in range(5):
        c = a @ b
    torch.cuda.synchronize()
    print(f"[ok] CUDA matmul: {tuple(c.shape)} on {c.device}, sum={float(c.sum()):.2f}")

    x = torch.randn(2, 3, 224, 224, device="cuda")
    conv = nn.Conv2d(3, 16, 3, padding=1).cuda()
    y = conv(x).relu()
    y.sum().backward()
    torch.cuda.synchronize()
    print(f"[ok] CUDA conv + backward: {tuple(y.shape)}")
    del a, b, c, x, y, conv
    torch.cuda.empty_cache()


def model_checks(device: torch.device) -> None:
    # CNN: original architecture, 128x128 -> (N, 2)
    cnn = cfg.build_cnn().to(device)
    cnn_params = sum(p.numel() for p in cnn.parameters())
    x = torch.randn(cfg.CNN_BATCH_SIZE, 3, cfg.IMG_SIZE_CNN, cfg.IMG_SIZE_CNN, device=device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    out = cnn(x)
    out.sum().backward()
    peak = torch.cuda.max_memory_allocated() / 1024**2 if device.type == "cuda" else None
    print(f"[ok] CNN forward+backward: ({cfg.CNN_BATCH_SIZE}, 3, {cfg.IMG_SIZE_CNN}, {cfg.IMG_SIZE_CNN}) -> {tuple(out.shape)} | params={cnn_params:,}"
          + (f" | peak GPU memory={peak:.0f} MiB" if peak else ""))
    del cnn, x, out
    cfg.cuda_cleanup()

    # VGG16: frozen features, 224x224 -> (N, 2); random weights here (only shapes/memory matter)
    vgg = cfg.build_vgg16(pretrained=False, freeze_features=True).to(device)
    frozen = sum(p.numel() for p in vgg.parameters() if not p.requires_grad)
    trainable = sum(p.numel() for p in vgg.parameters() if p.requires_grad)
    x = torch.randn(cfg.VGG_BATCH_SIZE, 3, cfg.IMG_SIZE_VGG, cfg.IMG_SIZE_VGG, device=device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    out = vgg(x)
    out.sum().backward()
    peak = torch.cuda.max_memory_allocated() / 1024**2 if device.type == "cuda" else None
    print(f"[ok] VGG16 forward+backward: ({cfg.VGG_BATCH_SIZE}, 3, {cfg.IMG_SIZE_VGG}, {cfg.IMG_SIZE_VGG}) -> {tuple(out.shape)} | trainable={trainable:,} frozen={frozen:,}"
          + (f" | peak GPU memory={peak:.0f} MiB" if peak else ""))
    del vgg, x, out
    cfg.cuda_cleanup()


def dataset_checks() -> None:
    print(f"data dir           : {cfg.DATA_DIR}")
    for split in cfg.SPLITS:
        d = cfg.DATA_DIR / split
        if not d.is_dir():
            print(f"  {split:<5}: MISSING")
            continue
        counts = {p.name: sum(1 for f in p.iterdir() if f.is_file()) for p in sorted(d.iterdir()) if p.is_dir()}
        print(f"  {split:<5}: {counts} total={sum(counts.values())}")
    for split in ("train", "test"):
        d = cfg.DATA_DIR / split
        if d.is_dir():
            ds = datasets.ImageFolder(str(d), transform=cfg.build_transforms(64, [0.5] * 3, [0.5] * 3))
            print(f"  ImageFolder({split}).class_to_idx = {ds.class_to_idx}")


def main() -> int:
    print("=" * 70)
    print("Cats vs Dogs - environment & forward-pass smoke test")
    print("=" * 70)
    print(f"python             : {sys.version.split()[0]}")
    print(f"executable         : {sys.executable}")
    print(f"torch              : {torch.__version__}")
    print(f"torchvision        : {torchvision.__version__}")
    print(f"TORCH_HOME         : {cfg.TORCH_CACHE_DIR}")
    print(f"torch.hub.get_dir(): {torch.hub.get_dir()}")
    print(f"storage root       : {cfg.STORAGE_ROOT}")
    cuda_checks()
    device = cfg.resolve_device()
    print(f"selected device    : {device}")
    model_checks(device)
    dataset_checks()
    print("=" * 70)
    print("smoke test complete")
    return 0


if __name__ == "__main__":
    sys.exit(main())
