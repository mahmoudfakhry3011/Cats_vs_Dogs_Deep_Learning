"""Shared configuration for the Cats vs Dogs graduation project.

All scripts import this module first so that TORCH_HOME (the pretrained-weight
cache) is redirected to D: before PyTorch is imported.  Paths are derived from
this file's location, so every script works from any current directory.
"""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

# --------------------------------------------------------------------------
# Locations
# --------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
STORAGE_ROOT = Path(os.environ.get("CATS_DOGS_STORAGE", r"D:\Cats_vs_Dogs_storage"))

DATA_DIR = STORAGE_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
ARCHIVE_PATH = RAW_DIR / "kagglecatsanddogs_5340.zip"
EXTRACTED_DIR = RAW_DIR / "PetImages"
SPLITS = ("train", "val", "test")

MODELS_DIR = STORAGE_ROOT / "models"
OUTPUTS_DIR = STORAGE_ROOT / "outputs"
TORCH_CACHE_DIR = STORAGE_ROOT / "torch_cache"

# Must happen before `import torch`: torch.hub reads TORCH_HOME when imported.
os.environ.setdefault("TORCH_HOME", str(TORCH_CACHE_DIR))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

for _dir in (DATA_DIR, RAW_DIR, MODELS_DIR, OUTPUTS_DIR, TORCH_CACHE_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------
# Dataset / training constants (preserved from the original scripts)
# --------------------------------------------------------------------------
DATASET_URL = (
    "https://download.microsoft.com/download/3/E/1/"
    "3E1C3F21-ECDB-4869-8368-6DEBA77B919F/kagglecatsanddogs_5340.zip"
)
ARCHIVE_EXPECTED_BYTES = 824_887_076
SEED = 42

# Fallback order only (alphabetical, same as ImageFolder).  The real class order
# is always read from the dataset folders or the saved model metadata.
CLASS_NAMES = ("Cat", "Dog")

IMG_SIZE_CNN = 128
IMG_SIZE_VGG = 224
CNN_MEAN = [0.5, 0.5, 0.5]
CNN_STD = [0.5, 0.5, 0.5]
VGG_MEAN = [0.485, 0.456, 0.406]
VGG_STD = [0.229, 0.224, 0.225]

CNN_BATCH_SIZE = 32
CNN_EPOCHS = 10
VGG_BATCH_SIZE = 4       # reduced from 16: MX450 has only 2 GB VRAM
VGG_EPOCHS = 5
LEARNING_RATE = 0.001

CNN_EVAL_BATCH_SIZE = 32
VGG_EVAL_BATCH_SIZE = 8  # small on purpose: 2 GB VRAM

# --------------------------------------------------------------------------
# Artifact paths
# --------------------------------------------------------------------------
CNN_CHECKPOINT = MODELS_DIR / "cnn_model.pth"
VGG_CHECKPOINT = MODELS_DIR / "vgg_model.pth"
CNN_LAST_CHECKPOINT = MODELS_DIR / "cnn_last.pth"
VGG_LAST_CHECKPOINT = MODELS_DIR / "vgg_last.pth"
CNN_HISTORY = OUTPUTS_DIR / "cnn_history.json"
VGG_HISTORY = OUTPUTS_DIR / "vgg_history.json"
CNN_META = MODELS_DIR / "cnn_meta.json"
VGG_META = MODELS_DIR / "vgg_meta.json"
METRICS_PATH = OUTPUTS_DIR / "eval_metrics.json"
EVAL_REPORT_PATH = OUTPUTS_DIR / "eval_report.txt"
MANIFEST_PATH = OUTPUTS_DIR / "data_manifest.json"

HISTORY_KEYS = ("train_loss", "val_loss", "train_acc", "val_acc")


# --------------------------------------------------------------------------
# Device / reproducibility helpers
# --------------------------------------------------------------------------
def resolve_device(force_cpu: bool = False) -> torch.device:
    """Return the torch device, honouring CATS_DOGS_DEVICE (e.g. 'cpu')."""
    if force_cpu:
        return torch.device("cpu")
    forced = os.environ.get("CATS_DOGS_DEVICE", "").strip().lower()
    if forced:
        if forced.startswith("cuda") and not torch.cuda.is_available():
            print("[warn] CATS_DOGS_DEVICE=cuda requested but CUDA is unavailable; using CPU")
            return torch.device("cpu")
        return torch.device(forced)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def cuda_cleanup() -> None:
    """Free cached GPU memory; safe to call on CPU-only machines."""
    import gc

    gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
        except Exception:  # pragma: no cover - defensive
            pass


def is_oom_error(exc: BaseException) -> bool:
    oom_type = getattr(torch.cuda, "OutOfMemoryError", None)
    if oom_type is not None and isinstance(exc, oom_type):
        return True
    if isinstance(exc, torch.OutOfMemoryError):
        return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


# --------------------------------------------------------------------------
# Models (architectures preserved exactly from the original scripts)
# --------------------------------------------------------------------------
class SimpleCNN(nn.Module):
    """Original CNN from scratch: 3 conv blocks (32/64/128) + dense 256."""

    def __init__(self, num_classes: int = 2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 16 * 16, 256), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def build_cnn(num_classes: int = 2) -> SimpleCNN:
    return SimpleCNN(num_classes=num_classes)


def build_vgg16(num_classes: int = 2, pretrained: bool = False, freeze_features: bool = True):
    """VGG16 with the original 25088 -> 256 -> 2 classifier."""
    from torchvision import models

    weights = models.VGG16_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.vgg16(weights=weights)
    if freeze_features:
        for p in model.features.parameters():
            p.requires_grad = False
    model.classifier = nn.Sequential(
        nn.Linear(512 * 7 * 7, 256),
        nn.ReLU(),
        nn.Dropout(0.5),
        nn.Linear(256, num_classes),
    )
    return model


# --------------------------------------------------------------------------
# Transforms (exactly the original preprocessing)
# --------------------------------------------------------------------------
def build_transforms(img_size: int, mean, std, augment: bool = False):
    from torchvision import transforms

    steps = [transforms.Resize((img_size, img_size))]
    if augment:
        steps.append(transforms.RandomHorizontalFlip())
    steps += [transforms.ToTensor(), transforms.Normalize(mean, std)]
    return transforms.Compose(steps)


def cnn_train_transform():
    return build_transforms(IMG_SIZE_CNN, CNN_MEAN, CNN_STD, augment=True)


def cnn_eval_transform():
    return build_transforms(IMG_SIZE_CNN, CNN_MEAN, CNN_STD, augment=False)


def vgg_train_transform():
    return build_transforms(IMG_SIZE_VGG, VGG_MEAN, VGG_STD, augment=True)


def vgg_eval_transform():
    return build_transforms(IMG_SIZE_VGG, VGG_MEAN, VGG_STD, augment=False)


# --------------------------------------------------------------------------
# DataLoader / class-order helpers
# --------------------------------------------------------------------------
def make_loader(dataset, batch_size: int, shuffle: bool, num_workers: int = 2, device=None):
    from torch.utils.data import DataLoader

    use_cuda = device is not None and torch.device(device).type == "cuda"
    kwargs = dict(
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=use_cuda,
    )
    if num_workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = 2
    return DataLoader(dataset, **kwargs)


def class_names_from_folder(split_dir) -> list[str]:
    """Class order used by torchvision.datasets.ImageFolder (sorted folder names)."""
    return sorted(p.name for p in Path(split_dir).iterdir() if p.is_dir())


# --------------------------------------------------------------------------
# Safe file helpers
# --------------------------------------------------------------------------
def save_json_atomic(path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def save_torch_atomic(obj, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
