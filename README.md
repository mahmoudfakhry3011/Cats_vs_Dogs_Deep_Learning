# Cats vs Dogs — Deep Learning Image Classification

Graduation project comparing two computer-vision approaches on the same data: a **convolutional neural network trained from scratch** and **VGG16 transfer learning** (a frozen ImageNet feature extractor with a new classifier). The project covers the complete workflow — dataset preparation, training, independent test-set evaluation, a **FastAPI** inference backend, and a **Streamlit** web application.

| Model | Approach | Input | Parameters | Best validation accuracy | Test accuracy |
|---|---|---|---|---|---|
| **CNN (from scratch)** | 3 convolution blocks (32 / 64 / 128 filters) + dense 256 + dropout 0.5 | 128 × 128 px | 8,482,626 (all trainable) | 86.50% (epoch 10) | **86.67%** (3,252 / 3,752) |
| **VGG16 (transfer learning)** | ImageNet-pretrained VGG16, frozen features + new classifier 25,088 → 256 → 2 | 224 × 224 px | 6,423,298 trainable (21,137,986 total) | 98.88% (epoch 4) | **98.67%** (3,702 / 3,752) |

**Bottom line:** on the untouched test set (3,752 images), VGG16 reaches **98.67%** accuracy versus **86.67%** for the from-scratch CNN — a gap of **+11.99 percentage points**. All numbers in this README come from the saved evaluation artifacts in [`outputs/`](outputs/).

> **Repository vs. external storage.** This repository tracks the source code, documentation, screenshots, sample images, model metadata and the small evaluation artifacts in `outputs/`. Datasets, virtual environments, caches, logs and the trained checkpoints (`cnn_model.pth`, `vgg_model.pth`) are intentionally **not** committed. The checkpoints are distributed as assets on the repository's [Releases](https://github.com/mahmoudfakhry3011/Cats_vs_Dogs_Deep_Learning/releases) page. See [section 8](#8-project-folder-structure) for the layout and [section 9](#9-installation) for setup.

### Quick start from a fresh clone (Windows PowerShell)

```powershell
git clone https://github.com/mahmoudfakhry3011/Cats_vs_Dogs_Deep_Learning.git
cd Cats_vs_Dogs_Deep_Learning
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# Download cnn_model.pth and vgg_model.pth from the Releases page into .\models\ (section 9, step 2)

# Terminal 1 — backend (uses this clone as the storage root: .\models\ for checkpoints, .\outputs\ for metrics)
$env:CATS_DOGS_STORAGE = (Get-Location).Path
.\.venv\Scripts\python.exe -u scripts\main.py

# Terminal 2 — frontend (run from the repository root so .streamlit\config.toml applies)
.\.venv\Scripts\python.exe -m streamlit run scripts\app.py --server.port 8501 --server.address 127.0.0.1
```

Open **http://127.0.0.1:8501**. Sections [8](#8-project-folder-structure)–[10](#10-exact-commands-to-run-the-backend-and-frontend) explain storage resolution, the default external `D:` layout and verification commands in detail.

---

## Contents

1. [Overview](#1-overview)
2. [Problem statement and objectives](#2-problem-statement-and-objectives)
3. [Dataset](#3-dataset)
4. [Dataset split](#4-dataset-split)
5. [CNN architecture and training configuration](#5-cnn-architecture-and-training-configuration)
6. [VGG16 transfer learning](#6-vgg16-transfer-learning)
7. [Technologies and libraries used](#7-technologies-and-libraries-used)
8. [Project folder structure](#8-project-folder-structure)
9. [Installation](#9-installation)
10. [Exact commands to run the backend and frontend](#10-exact-commands-to-run-the-backend-and-frontend)
11. [How to use the web application](#11-how-to-use-the-web-application)
12. [API endpoints and examples](#12-api-endpoints-and-examples)
13. [Evaluation results and comparison](#13-evaluation-results-and-comparison)
14. [Screenshots of the application](#14-screenshots-of-the-application)
15. [Limitations and possible future improvements](#15-limitations-and-possible-future-improvements)
16. [Verification and reproducibility](#16-verification-and-reproducibility)

---

## 1. Overview

This project studies binary image classification (Cat vs Dog) under a realistic constraint: a single consumer laptop GPU with **2 GB of VRAM**. Two models are trained on the same train/validation/test split:

- **SimpleCNN** — a small convolutional network trained from random initialisation, learning all of its features from the training set.
- **VGG16** — a deep 16-layer network pretrained on ImageNet; its convolutional feature extractor is frozen and only a lightweight classifier is trained on the Cat/Dog data (feature-extraction transfer learning).

Both trained checkpoints are served through a REST API and a browser interface where a user can upload a photo, choose a model, and see the predicted class, confidence, probability distribution, device, and inference time.

**Project highlights**

- Reproducible, leak-free dataset pipeline with a saved manifest (`data_manifest.json`).
- Both models evaluated on the **independent test set only** (3,752 images never used for training or checkpoint selection) with accuracy, precision, recall, F1-score, per-class metrics and confusion matrices.
- Training safeguards: atomic checkpointing, resumable last-epoch state, skip-if-valid, metadata/history JSON, CUDA OOM detection with batch-size halving, forward-pass checks.
- FastAPI backend with health/status endpoints, input validation, graceful error handling and CPU fallback per model.
- Streamlit frontend tested end-to-end for both models, invalid uploads, unsupported formats and backend-offline behaviour.
- Verified live on Windows 11 with an NVIDIA GeForce MX450 (2,048 MiB), PyTorch 2.14.1+cu126.

---

## 2. Problem statement and objectives

**Problem.** Given a photograph, decide whether it shows a cat or a dog. This is a classic binary image-classification problem, but it is difficult because of large variation in pose, breed, fur colour, scale, lighting, background clutter, occlusion and image quality. The project asks a practical question: *how much accuracy does a deep pretrained feature extractor provide compared with a small CNN trained from scratch on the same data, and can both be delivered as a working application on modest hardware?*

**Objectives**

1. Prepare a clean, reproducible Cat/Dog dataset with validated images and disjoint train / validation / test splits.
2. Implement and train the original lightweight CNN architecture from scratch (128 × 128 input, 32/64/128 filters, dense 256, dropout 0.5).
3. Implement and train VGG16 transfer learning by freezing ImageNet-pretrained convolutional features and training a new classifier (25,088 → 256 → 2).
4. Evaluate both trained models on the independent test set with accuracy, precision, recall, F1-score, per-class metrics, confusion matrices, learning curves and a comparison chart.
5. Serve both models through a FastAPI backend and expose them in a Streamlit web interface with model selection, upload validation and clear error messages.
6. Document the methodology, results, verification evidence, limitations and reproduction commands truthfully.

**Scope.** Closed-set binary classification (Cat, Dog). VGG16 is used as a frozen feature extractor, not fine-tuned. The original architectures, input sizes, normalization, optimizer, learning rate, loss and epoch counts are preserved from the project brief; the one required methodology adjustment is the VGG16 batch size (16 → 4) to fit the 2 GB GPU.

---

## 3. Dataset

### 3.1 Source

- **Dataset:** Kaggle Cats and Dogs / PetImages archive (12,500 Cat + 12,500 Dog images).
- **Archive used:** `kagglecatsanddogs_5340.zip`, **824,887,076 bytes**, downloaded from the Microsoft-hosted URL defined in `scripts\config.py`:
  `https://download.microsoft.com/download/3/E/1/3E1C3F21-ECDB-4869-8368-6DEBA77B919F/kagglecatsanddogs_5340.zip`
- **Raw location:** `<STORAGE_ROOT>\data\raw\kagglecatsanddogs_5340.zip`, extracted to `<STORAGE_ROOT>\data\raw\PetImages\{Cat,Dog}\`. `STORAGE_ROOT` is the external storage root (default `D:\Cats_vs_Dogs_storage`, overridable with `CATS_DOGS_STORAGE`; see section 8).

### 3.2 Preparation (`scripts\prepare_data.py`)

The preparation script is idempotent and keeps every large file outside the repository, under the storage root:

1. Reuses the existing archive if its size matches the expected 824,887,076 bytes (resumable download if incomplete, never downloads twice).
2. Verifies the ZIP CRC and extracts only `PetImages/` entries safely.
3. Fully decodes every image with Pillow (`verify()`, then `load()` and `convert("RGB")`) to detect corrupt files.
4. Ignores non-image files and removes invalid images.
5. Splits each class with a fixed seed (42), stratified and balanced (70% / 15% / 15%), copying each source image into exactly one split.
6. Verifies there are no overlaps or missing images, writes the split folders and updates `<STORAGE_ROOT>\outputs\data_manifest.json` (a copy is tracked in the repository's `outputs/`).
7. Re-running is safe: if the existing split folders already match the computed assignment, copying is skipped.

**Validation results** (from `data_manifest.json`):

| Item | Result |
|---|---|
| Raw image files | 12,500 Cat + 12,500 Dog = 25,000 |
| Non-image files ignored | `Cat/Thumbs.db`, `Dog/Thumbs.db` |
| Invalid images removed | 2 — `Cat/666.jpg` and `Dog/11702.jpg` (both 0-byte files) |
| Usable images | **12,499 Cat + 12,499 Dog = 24,998** |
| Class order | `{"Cat": 0, "Dog": 1}` (verified from folder order and model metadata) |

No image was duplicated to force class counts. The two zero-byte files are the known corrupt files of this archive; they are absent from every split.

### 3.3 Preprocessing

Preprocessing is defined in `scripts\config.py` and shared by training, evaluation, and the API so that no preprocessing mismatch is possible.

| Model | Split | Transform pipeline |
|---|---|---|
| CNN | Training | `Resize((128, 128))` → `RandomHorizontalFlip()` → `ToTensor()` → `Normalize([0.5,0.5,0.5], [0.5,0.5,0.5])` |
| CNN | Validation / Test / API | `Resize((128, 128))` → `ToTensor()` → `Normalize([0.5,0.5,0.5], [0.5,0.5,0.5])` |
| VGG16 | Training | `Resize((224, 224))` → `RandomHorizontalFlip()` → `ToTensor()` → `Normalize([0.485,0.456,0.406], [0.229,0.224,0.225])` |
| VGG16 | Validation / Test / API | `Resize((224, 224))` → `ToTensor()` → `Normalize([0.485,0.456,0.406], [0.229,0.224,0.225])` |

- Horizontal flipping is the only augmentation and is applied to training data only.
- CNN normalization maps pixel values to approximately `[-1, 1]`; VGG16 uses the standard ImageNet mean and standard deviation because its features were pretrained with that normalization.
- Class order is never hard-coded in the evaluation or serving paths: it comes from the sorted `ImageFolder` folders (`Cat`, `Dog`), is recorded in `<STORAGE_ROOT>\models\*_meta.json` during training, and is cross-checked before evaluation and when loading the API.

---

## 4. Dataset split

The split is stratified per class using `random.Random(42)`: within each class the sorted file names are shuffled, then split with `int(n × 0.70)` for training, `int(n × 0.15)` for validation and the remainder for testing.

| Split | Cat | Dog | Total | Share of usable data |
|---|---|---|---|---|
| **Training** | 8,749 | 8,749 | **17,498** | 70.00% (69.998%) |
| **Validation** | 1,874 | 1,874 | **3,748** | 15.00% (14.993%) |
| **Testing** | 1,876 | 1,876 | **3,752** | 15.00% (15.009%) |
| **Total** | **12,499** | **12,499** | **24,998** | 100% |

- **No leakage:** the manifest records `disjoint: true`, `covers_all_usable: true`, `unique_source_images: 24,998`. An independent re-check confirmed `train ∩ val = ∅`, `train ∩ test = ∅`, `val ∩ test = ∅`, and that the union contains 24,998 unique source images.
- **Integrity hashes:** `outputs/data_manifest.json` (tracked in the repository; written to `<STORAGE_ROOT>\outputs\` by `prepare_data.py`) stores SHA-256 hashes of each split's sorted file list (seed 42), so the exact split can be audited.
- **Usage discipline:** training used the training split only; checkpoints were chosen by validation accuracy only; the test split was used once for final evaluation and never for training, model selection or early stopping.

---

## 5. CNN architecture and training configuration

### 5.1 Architecture (SimpleCNN, from scratch)

Implemented in `scripts\config.py` (`SimpleCNN`), exactly as in the original project script.

| # | Layer | Output shape | Parameters |
|---|---|---|---|
| 1 | `Conv2d(3 → 32, kernel 3×3, padding 1)` + `ReLU` + `MaxPool2d(2)` | 32 × 64 × 64 | 896 |
| 2 | `Conv2d(32 → 64, kernel 3×3, padding 1)` + `ReLU` + `MaxPool2d(2)` | 64 × 32 × 32 | 18,496 |
| 3 | `Conv2d(64 → 128, kernel 3×3, padding 1)` + `ReLU` + `MaxPool2d(2)` | 128 × 16 × 16 | 73,856 |
| 4 | `Flatten` | 32,768 | 0 |
| 5 | `Linear(32768 → 256)` + `ReLU` + `Dropout(0.5)` | 256 | 8,388,864 |
| 6 | `Linear(256 → 2)` | 2 logits (Cat, Dog) | 514 |
| | **Total** | | **8,482,626** |

### 5.2 Training configuration

| Setting | Value |
|---|---|
| Input size | 128 × 128 × 3 |
| Normalization | mean `[0.5, 0.5, 0.5]`, std `[0.5, 0.5, 0.5]` |
| Training augmentation | `RandomHorizontalFlip()` (p = 0.5) |
| Loss function | Cross-entropy (`nn.CrossEntropyLoss`) |
| Optimizer | Adam, learning rate **0.001** |
| Batch size | **32** (training and validation) |
| Epochs | **10** |
| Random seed | 42 |
| Device | CUDA — NVIDIA GeForce MX450 |
| Checkpoint criterion | Highest validation accuracy (`val_acc > best_acc`) |
| Best validation accuracy | **0.864995** (86.50%) at **epoch 10** |
| Training time | **7.7 minutes** (~44–49 s per epoch) |
| Saved artifacts (under `STORAGE_ROOT`) | `models\cnn_model.pth` (33,935,205 bytes), `models\cnn_last.pth` (resume state, not published), `models\cnn_meta.json`, `outputs\cnn_history.json` |

The training log was written to `<STORAGE_ROOT>\outputs\cnn_train.log` during development (logs are not committed to the repository).

---

## 6. VGG16 transfer learning

### 6.1 Architecture

Built with `torchvision.models.vgg16(weights=VGG16_Weights.IMAGENET1K_V1)`. All parameters of `model.features` are frozen (`requires_grad = False`); the original three fully connected layers of VGG16 are replaced by a new classifier.

| Component | Detail | Parameters |
|---|---|---|
| Feature extractor | Standard VGG16 convolutional stack (13 conv + 5 max-pool layers), **frozen** | 14,714,688 (not trained) |
| Feature map | 512 × 7 × 7 = 25,088 values per image | — |
| New classifier | `Linear(25088 → 256)` → `ReLU` → `Dropout(0.5)` → `Linear(256 → 2)` | **6,423,298** (trainable) |
| **Total model** | | **21,137,986** |

This is **feature-extraction transfer learning**: the ImageNet-pretrained filters act as a fixed feature extractor, and only the new classifier learns the Cat/Dog decision boundary. `vgg_model.pth` is 84,563,425 bytes because it stores the frozen VGG16 features plus the new classifier — not VGG16's original 4096-unit fully connected layers. The pretrained torchvision weights used during training are cached separately at `<STORAGE_ROOT>\torch_cache\hub\checkpoints\vgg16-397923af.pth` (553,433,881 bytes, SHA-256 `397923af…a5bf0`). This cache is only needed when training VGG16; inference builds the architecture with `pretrained=False` and loads the trained checkpoint, so nothing is downloaded at serving time.

### 6.2 Training configuration

| Setting | Value |
|---|---|
| Input size | 224 × 224 × 3 |
| Normalization | mean `[0.485, 0.456, 0.406]`, std `[0.229, 0.224, 0.225]` (ImageNet) |
| Training augmentation | `RandomHorizontalFlip()` (p = 0.5) |
| Loss function | Cross-entropy (`nn.CrossEntropyLoss`) |
| Optimizer | Adam, learning rate **0.001**, applied to the trainable classifier parameters only |
| Batch size | **4** (reduced from the original 16 because the MX450 has only 2 GB VRAM; the script also halves the batch automatically if CUDA runs out of memory — this was not triggered in the final run) |
| Epochs | **5** |
| Random seed | 42 |
| Device | CUDA — NVIDIA GeForce MX450 |
| Checkpoint criterion | Highest validation accuracy |
| Best validation accuracy | **0.988794** (98.88%) at **epoch 4** — this epoch's weights are saved as `vgg_model.pth` |
| Epoch 5 validation accuracy | 0.987460 (98.75%) — not saved as the best checkpoint |
| Training time | **37.9 minutes** (~421–520 s per epoch) |
| Saved artifacts (under `STORAGE_ROOT`) | `models\vgg_model.pth` (84,563,425 bytes), `models\vgg_last.pth` (resume state, not published), `models\vgg_meta.json`, `outputs\vgg_history.json` |

The training log was written to `<STORAGE_ROOT>\outputs\vgg16_train.log` during development (logs are not committed to the repository). `--resume` can continue from `models\vgg_last.pth` after an interruption (optimizer state, completed epoch, best accuracy and history are restored); with 5 of 5 epochs already completed, `--resume` is a safe no-op.

---

## 7. Technologies and libraries used

| Layer | Technology | Version | Purpose |
|---|---|---|---|
| Language | Python | 3.13.14 | All scripts and services (virtual environment; see `requirements.txt`) |
| Deep learning | PyTorch | 2.14.1+cu126 | Model definition, training, inference |
| Models / data | torchvision | 0.29.1+cu126 | `vgg16` with ImageNet weights, `datasets.ImageFolder`, transforms |
| Arrays | NumPy | 2.5.5 | Array operations and metric inputs |
| Images | Pillow | 13.0.0 | Image validation, decoding, RGB conversion |
| Metrics | scikit-learn | 1.10.0 | Accuracy, precision/recall/F1, classification report, confusion matrix |
| Plots | matplotlib | 3.11.2 | Learning curves, confusion-matrix charts, comparison chart |
| Backend | FastAPI | 0.168.5 | REST API (`/`, `/health`, `/models`, `/predict`) |
| ASGI server | Uvicorn | 0.58.0 | Serves the FastAPI app on `127.0.0.1:8000` |
| Forms / uploads | python-multipart | 0.0.37 | Multipart image uploads in FastAPI |
| Frontend | Streamlit | 1.69.0 | Interactive browser UI on `127.0.0.1:8501` |
| HTTP client | requests | 2.34.2 | Frontend → backend calls; test scripts |
| Documentation | python-docx | 1.2.0 | Generates the Word graduation report (`scripts\build_report.py`) — not needed by the app |
| GPU runtime | CUDA 12.6 / cuDNN 91002 | via PyTorch cu126 wheels | GPU acceleration on driver 551.52 (CUDA 12.4 driver, minor-version compatibility) |
| Supporting packages | pydantic 2.14.4, starlette 1.11.2, lxml 6.2.1 | FastAPI validation (`pydantic` is also pinned in `requirements.txt` because `main.py` imports it directly), ASGI toolkit, DOCX XML engine |

**Environment used for all reported results**

| Component | Value |
|---|---|
| OS | Windows 11 Pro (10.0.26300) |
| CPU / RAM | 8 logical processors / 15.79 GB |
| GPU | NVIDIA GeForce MX450, 2,048 MiB VRAM, compute capability 7.5 |
| NVIDIA driver | 551.52 (CUDA 12.4 driver); PyTorch CUDA runtime 12.6 |
| Storage layout | Repository on `C:`; `.venv`, data, models, outputs and caches kept under a separate storage root on `D:` (`CATS_DOGS_STORAGE` overrides the storage root; a fresh clone can use the repository root instead — see section 8) |
| `torch.cuda.is_available()` | `True` — verified with real CUDA matmul and conv + backward passes (`scripts\smoke_test.py`) |

All pinned dependencies are listed in [`requirements.txt`](requirements.txt). `pip check` reports no broken requirements.

---

## 8. Project folder structure

### 8.1 Repository layout (tracked in Git)

```text
Cats_vs_Dogs_Deep_Learning\
├── .gitignore                       # excludes venvs, caches, datasets, logs and *.pth checkpoints
├── .streamlit\config.toml           # Streamlit theme, maxUploadSize = 10, fileWatcherType = none
├── README.md                        # this file
├── requirements.txt                 # pinned dependencies (Python 3.13, PyTorch cu126)
├── scripts\
│   ├── originals\                   # untouched original scripts from the project brief (reference only)
│   │   ├── train_cnn.py
│   │   ├── train_vgg16.py
│   │   └── eval.py
│   ├── config.py                    # paths, constants, transforms, model builders, seed/OOM helpers, atomic saves
│   ├── prepare_data.py              # download, validate, stratified split, manifest (idempotent)
│   ├── train_cnn.py                 # trains SimpleCNN from scratch
│   ├── train_vgg16.py               # trains VGG16 (frozen ImageNet features + new classifier)
│   ├── eval.py                      # independent test-set evaluation, metrics, charts
│   ├── smoke_test.py                # environment / CUDA / forward-pass / dataset checks
│   ├── main.py                      # FastAPI backend entry point (app object, main())
│   ├── app.py                       # Streamlit frontend entry point
│   ├── test_api.py                  # end-to-end API checks
│   └── build_report.py              # regenerates the Word report from artifacts (optional; needs python-docx)
├── screenshots\                     # 10 screenshots of the running application (see section 14)
│   ├── ui_01_home.png
│   ├── ui_02_sidebar_both_models.png
│   ├── ui_03_cnn_cat.png
│   ├── ui_04_vgg_cat.png
│   ├── ui_05_vgg_dog.png
│   ├── ui_06_cnn_dog.png
│   ├── ui_07_invalid_corrupt_jpg.png
│   ├── ui_08_unsupported_txt.png
│   ├── ui_09_backend_offline.png
│   └── ui_10_backend_offline_predict_error.png
├── sample_images\                   # two test-set images used for manual / API checks
│   ├── sample_cat.jpg               # 429 × 475 px
│   └── sample_dog.jpg               # 427 × 480 px
├── outputs\                         # small evaluation artifacts (no logs)
│   ├── cnn_history.json, vgg_history.json
│   ├── cnn_curves.png, vgg_curves.png
│   ├── cnn_confusion.png, vgg_confusion.png
│   ├── comparison.png
│   ├── eval_metrics.json
│   ├── eval_report.txt
│   └── data_manifest.json
└── models\                          # model metadata only (no *.pth checkpoints)
    ├── cnn_meta.json
    └── vgg_meta.json
```

Not tracked in Git: the trained checkpoints (`*.pth`, distributed via Releases), the dataset, virtual environments, caches, logs and the Word graduation report.

### 8.2 External storage layout (`STORAGE_ROOT`)

Larger files live outside the repository under a single **storage root**:

| Location under `STORAGE_ROOT` | Needed to run the app? | Contents |
|---|---|---|
| `models\cnn_model.pth`, `models\vgg_model.pth` | **Yes** | Trained checkpoints (33,935,205 and 84,563,425 bytes) — download from the Releases page |
| `models\cnn_meta.json`, `models\vgg_meta.json` | Recommended | Class order and training metadata (a copy is tracked in the repository under `models\`) |
| `outputs\eval_metrics.json` | Recommended | Test accuracies shown by `/health` and the UI (a copy is tracked in the repository under `outputs\`) |
| `outputs\` histories, charts, report, manifest | No | Evaluation artifacts (copies are tracked in the repository under `outputs\`) |
| `data\raw\`, `data\train|val|test\` | No | Dataset created by `scripts\prepare_data.py` (~2.4 GB); needed only for training and evaluation |
| `torch_cache\` | No | Cached ImageNet VGG16 weights (`TORCH_HOME`); used only when training VGG16 |
| `pip_cache\` | No | pip wheel cache used during development |

### 8.3 How paths are resolved

`scripts\config.py` defines the storage root and derives every large-file path from it:

```python
STORAGE_ROOT = Path(os.environ.get("CATS_DOGS_STORAGE", r"D:\Cats_vs_Dogs_storage"))
DATA_DIR = STORAGE_ROOT / "data"
MODELS_DIR = STORAGE_ROOT / "models"
OUTPUTS_DIR = STORAGE_ROOT / "outputs"
TORCH_CACHE_DIR = STORAGE_ROOT / "torch_cache"
```

- **`CATS_DOGS_STORAGE` unset:** the storage root is `D:\Cats_vs_Dogs_storage` (the location used for the recorded results). On a machine without a `D:` drive, creating the storage folders at import fails, so set `CATS_DOGS_STORAGE` explicitly.
- **`CATS_DOGS_STORAGE` set:** it can be any folder. Setting it to the repository root makes the app look for `models\cnn_model.pth`, `models\vgg_model.pth`, `models\*_meta.json` and `outputs\eval_metrics.json` inside the clone.
- At import, `config.py` creates the storage folders (`data`, `data\raw`, `models`, `outputs`, `torch_cache`) if they do not exist. `TORCH_HOME` is set to `TORCH_CACHE_DIR` before PyTorch is imported unless it is already defined in the environment.
- `scripts\main.py` loads the checkpoints from `STORAGE_ROOT\models\` and reads `STORAGE_ROOT\outputs\eval_metrics.json` for the test accuracies and `STORAGE_ROOT\models\{cnn,vgg}_meta.json` when present. **There is no separate fallback to the repository folder:** the repository's `models\` and `outputs\` are searched only when `CATS_DOGS_STORAGE` points to the repository root (or the files are copied into the default `D:\Cats_vs_Dogs_storage`).
- `scripts\app.py` has no storage-path dependency; it calls the backend at `CATS_DOGS_API_URL` (default `http://127.0.0.1:8000`).
- All scripts resolve their own files relative to `config.py`, so they work from any current working directory. `CATS_DOGS_DEVICE=cpu` forces CPU inference or training.

---

## 9. Installation

The commands below were tested on Windows 11 with Python 3.13.14 and an NVIDIA GeForce MX450; PowerShell is assumed. On the original machine the environment and large files lived in a separate `D:` storage folder; a fresh clone can instead use the repository root as its storage root (Option A below), or any other folder.

**Prerequisites**

- Python 3.13 (`py -3.13` launcher, or `python` pointing to Python 3.13).
- Git, to clone the repository.
- Optional NVIDIA GPU with a recent driver for CUDA; the code falls back to CPU automatically when CUDA is unavailable (`CATS_DOGS_DEVICE=cpu` forces CPU).
- Disk space: the installed environment with PyTorch cu126 wheels is several GB; training or evaluation additionally needs about 2.4 GB for the dataset under `data\`.

**Step 1 — Clone the repository and install the dependencies**

```powershell
git clone https://github.com/mahmoudfakhry3011/Cats_vs_Dogs_Deep_Learning.git
cd Cats_vs_Dogs_Deep_Learning
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

- If `py` is not available, create the environment with `python -m venv .venv` using Python 3.13 on `PATH`.
- `.venv\` is ignored by `.gitignore`.
- `requirements.txt` pins the exact versions used for the recorded results (Python 3.13, PyTorch cu126 wheels and all runtime, evaluation and documentation libraries). `pydantic` is pinned explicitly because `main.py` imports it directly; `python-docx` is only needed by `scripts\build_report.py`.
- **CPU-only machine:** replace the two `+cu126` pins in `requirements.txt` with the CPU builds from `https://download.pytorch.org/whl/cpu` (see the comment at the top of the file); the code falls back to CPU automatically.
- **Other platforms:** the pins were only tested on Windows with Python 3.13; on macOS or Linux choose the matching PyTorch wheels for your platform and Python version (not tested here).
- `pip check` reports no broken requirements.

**Step 2 — Download the trained checkpoints (required for inference)**

The two best checkpoints are **not** stored in Git history; they are attached to the repository's Releases page:

`https://github.com/mahmoudfakhry3011/Cats_vs_Dogs_Deep_Learning/releases`

| File | Bytes | SHA-256 | Purpose |
|---|---:|---|---|
| `cnn_model.pth` | 33,935,205 | `2a78a890f2aa84734457c3eabaf1f946dd6d65034c0c26de72737df408bc21a8` | Best CNN (epoch 10) — **required** |
| `vgg_model.pth` | 84,563,425 | `e8c3b26f9c666822839698bcf5c64a1d5dab993cce2a7636c37203efb9e7c1f5` | Best VGG16 (epoch 4) — **required** |
| `cnn_meta.json` | 858 | `bdbda7c82b2c58637bfe604f743a630f6bc4e45f86bac53b518c81aeb44f21c1` | Class order / metadata (also tracked in `models\`) |
| `vgg_meta.json` | 1,148 | `b8ef922fab562dc69444faaff418a2a96697c63f0482a1cc081abda5f4cd478c` | Class order / metadata (also tracked in `models\`) |

`cnn_last.pth` and `vgg_last.pth` are training-resume state; they are not needed for inference and are not published.

Choose **one** checkpoint location:

**Option A — repository root as the storage root (recommended for a fresh clone; no `D:` drive needed)**

```powershell
# from the repository root
New-Item -ItemType Directory -Force -Path .\models | Out-Null
# copy or move the downloaded cnn_model.pth and vgg_model.pth into .\models\

# backend terminal only: point the storage root at this clone
$env:CATS_DOGS_STORAGE = (Get-Location).Path
```

- Required files: `models\cnn_model.pth` and `models\vgg_model.pth` (the downloaded checkpoints).
- `models\cnn_meta.json` and `models\vgg_meta.json` are already tracked in the repository and are used automatically.
- `outputs\eval_metrics.json` is already tracked in the repository at the repository root, so `/health` and the sidebar can display the test accuracies.
- `data\` and `torch_cache\` may be created in the clone by `config.py`; they are ignored by `.gitignore`, and `*.pth` is ignored so downloaded checkpoints cannot be committed by accident.
- Set `CATS_DOGS_STORAGE` in every new backend terminal (section 10).

**Option B — default storage root (`D:\Cats_vs_Dogs_storage`) or any custom folder**

```powershell
# default storage root: copy the downloaded files into
#   D:\Cats_vs_Dogs_storage\models\cnn_model.pth
#   D:\Cats_vs_Dogs_storage\models\vgg_model.pth
#   (recommended: cnn_meta.json, vgg_meta.json into D:\Cats_vs_Dogs_storage\models\)
#   (recommended: eval_metrics.json into D:\Cats_vs_Dogs_storage\outputs\)
# or point CATS_DOGS_STORAGE at any folder that contains models\cnn_model.pth and models\vgg_model.pth:
$env:CATS_DOGS_STORAGE = "X:\some\folder"
```

- With `CATS_DOGS_STORAGE` unset, the app looks in `D:\Cats_vs_Dogs_storage\models\`. This is the layout used for the recorded results; on a machine without a `D:` drive, use Option A or set `CATS_DOGS_STORAGE` to another folder.
- With Option B, the backend does **not** read the tracked `models\*_meta.json` or `outputs\eval_metrics.json` from the repository unless they also exist under the chosen storage root. Inference still works without them (class order falls back to the sorted training folders or `Cat`, `Dog`), but accuracy fields in `/health` stay `null` until `eval_metrics.json` is present.
- For both options, checkpoints are located only through `STORAGE_ROOT\models\` — see section 8.3.

**Step 3 — Prepare the dataset (optional; only for training, evaluation or the dataset checks in `smoke_test.py`)**

With Option A, `prepare_data.py` writes the dataset into `<repository>\data\` (ignored by Git); with Option B it writes into `<STORAGE_ROOT>\data\`.

```powershell
$env:PYTHONIOENCODING = "utf-8"   # optional: readable UTF-8 output in PowerShell
.\.venv\Scripts\python.exe scripts\prepare_data.py
# Rebuild split folders from scratch if ever needed: add --force
```

The script downloads the archive if it is missing (or reuses a complete archive already in the storage root), extracts it, validates all 25,000 images, removes the two 0-byte files, writes the splits and the manifest. It is safe to re-run: existing complete outputs are detected and skipped.

**Smoke test (optional, read-only; needs the dataset)**

```powershell
.\.venv\Scripts\python.exe scripts\smoke_test.py
# Checks Python/PyTorch/CUDA, real CUDA matmul + conv/backward, forward/backward passes for both
# architectures with peak GPU memory, dataset counts and ImageFolder class order.
```

**Regenerate the Word report (optional; not needed by the app)**

`scripts\build_report.py` rebuilds the Word graduation report from the evaluation artifacts, screenshots and metadata under `STORAGE_ROOT` (`pip install python-docx==1.2.0` is included in `requirements.txt`). Run it from the repository root:

```powershell
.\.venv\Scripts\python.exe scripts\build_report.py
```

---

## 10. Exact commands to run the backend and frontend

The commands below assume the virtual environment is `.venv` in the repository root (section 9, step 1) and PowerShell as the shell. Open **two PowerShell terminals** in the repository root.

### Terminal 1 — FastAPI backend

```powershell
$env:PYTHONIOENCODING = "utf-8"                  # optional: readable UTF-8 output in PowerShell
$env:CATS_DOGS_STORAGE = (Get-Location).Path    # Option A: checkpoints live in <repository>\models
# Option B (default D:\Cats_vs_Dogs_storage or a custom folder): omit the CATS_DOGS_STORAGE line
# or set it to your storage folder, e.g. $env:CATS_DOGS_STORAGE = "X:\some\folder"

.\.venv\Scripts\python.exe -u scripts\main.py
```

- Works from any working directory (the example runs from the repository root).
- Backend URL: **http://127.0.0.1:8000**
- Interactive Swagger docs: **http://127.0.0.1:8000/docs**
- Startup takes a few seconds while both checkpoints are loaded. Expected log lines (the path depends on `STORAGE_ROOT`):
  `CNN (from scratch) loaded from <STORAGE_ROOT>\models\cnn_model.pth on cuda (classes=['Cat', 'Dog'])`
  `VGG16 (transfer learning) loaded from <STORAGE_ROOT>\models\vgg_model.pth on cuda (classes=['Cat', 'Dog'])`
- If a checkpoint is missing, the backend still starts: `/health` reports that model as unavailable and `/predict` returns HTTP 503 for it, while the other model keeps working.
- Optional arguments: `--host 127.0.0.1 --port 8000`. Optional environment variables: `CATS_DOGS_DEVICE=cpu` (force CPU) and `CATS_DOGS_STORAGE=<path>`.
- Stop with `Ctrl+C`.

### Terminal 2 — Streamlit frontend

Run from the repository root so `.streamlit\config.toml` (theme, 10 MB upload limit, no file watcher) is applied:

```powershell
.\.venv\Scripts\python.exe -m streamlit run scripts\app.py --server.port 8501 --server.address 127.0.0.1
```

- Frontend URL: **http://127.0.0.1:8501**
- The backend must be running first for predictions; if it is down, the sidebar shows **Backend offline** with instructions and a **Refresh backend status** button.
- Override the backend address if needed: `$env:CATS_DOGS_API_URL = "http://127.0.0.1:8000"`.
- Stop with `Ctrl+C`.

### Verify the running API

```powershell
# Full end-to-end API checks (53 checks when both models are available)
.\.venv\Scripts\python.exe scripts\test_api.py --require-cnn --require-vgg

# Quick status checks (PowerShell)
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod http://127.0.0.1:8501/_stcore/health

# Single prediction with Windows' built-in curl.exe (run from the repository root)
curl.exe -X POST "http://127.0.0.1:8000/predict" -F "file=@sample_images\sample_cat.jpg" -F "model=vgg16"
```

### Training and evaluation commands (already completed — do not re-run unless intentionally retraining)

> **Warning:** training and evaluation write to `STORAGE_ROOT\models\` and `STORAGE_ROOT\outputs\`. Do not point `CATS_DOGS_STORAGE` at the repository root for these commands unless you intend to overwrite the tracked `models\*_meta.json` and `outputs\` files. Use a separate storage root (for example the default `D:\Cats_vs_Dogs_storage` or another folder) for training and evaluation.

```powershell
# Training: REPLACES / regenerates checkpoints and history! Use only with the --force flag if you really want to retrain.
# Requires the dataset under <STORAGE_ROOT>\data (see section 9, step 3).
.\.venv\Scripts\python.exe scripts\train_cnn.py
.\.venv\Scripts\python.exe scripts\train_vgg16.py

# Without --force, both scripts first validate an existing checkpoint + history and skip training:
#   "[check] valid ... checkpoint and history already exist (best val acc ...)."
#   "[check] skipping training. Use --force to retrain or --resume to continue an interrupted run."

# Resume an interrupted training run without repeating completed epochs:
.\.venv\Scripts\python.exe scripts\train_cnn.py --resume
.\.venv\Scripts\python.exe scripts\train_vgg16.py --resume --epochs 10

# Evaluation: loads the best checkpoints read-only and rewrites the metrics/plots in <STORAGE_ROOT>\outputs
.\.venv\Scripts\python.exe scripts\eval.py
```

**Avoid `--force`** unless you intend to retrain from scratch: it overwrites the existing model checkpoints. The evaluation script only reads checkpoints; it does not modify them.

---

## 11. How to use the web application

1. Start the backend and frontend with the commands in section 10 and open **http://127.0.0.1:8501**.
2. **Check the sidebar:** it shows **Backend online**, the active device (`cuda · NVIDIA GeForce MX450`), and each model with its test accuracy:
   `✅ CNN (from scratch) — test acc 86.67%` and `✅ VGG16 (transfer learning) — test acc 98.67%`.
3. **Choose a model** in the sidebar radio: *CNN (from scratch)* or *VGG16 (transfer learning)*. The sidebar card updates with the input size, architecture and training summary for the selected model.
4. **Upload a photo** (JPG, PNG, BMP or WEBP, up to 10 MB) using the uploader. The preview shows the file name, pixel dimensions and size. Empty, oversized or unreadable files are rejected with a clear error message.
5. Click **Classify with CNN (from scratch)** or **Classify with VGG16 (transfer learning)**.
6. The **Prediction** panel shows:
   - the predicted class with a cat/dog emoji and the confidence percentage;
   - probability bars for both classes (sorted from highest to lowest);
   - a low-confidence warning when confidence is below 60%;
   - `Model: … · Device: cuda · <inference_ms> ms`.
7. Switch models in the sidebar and press the new classify button to compare predictions on the same image. Changing the model or uploading a different image resets the result panel until you classify again.
8. If the backend is stopped, the sidebar shows **Backend offline** with the error details and a start hint; classifying shows *"Cannot reach the backend at http://127.0.0.1:8000…"* instead of crashing. Restart the backend and reload (or press **Refresh backend status**) to recover.

The application validates uploads twice — in the Streamlit UI (client-side checks, uploader `type` filter, `maxUploadSize = 10`) and in the FastAPI backend (extension, 10 MB byte limit, 50-megapixel limit, Pillow decode). Images are sent only to the locally running backend; no external service is involved.

For orientation, the home page and sidebar are shown in [section 14](#14-screenshots-of-the-application).

---

## 12. API endpoints and examples

**Base URL:** `http://127.0.0.1:8000`

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Service name, version and endpoint list |
| `GET` | `/health` | Backend status, device/GPU info, model availability, class order and saved test metrics |
| `GET` | `/models` | Model keys, display names and availability |
| `POST` | `/predict` | Multipart form upload (`file`) + model selection (`model` = `cnn` or `vgg16`) |
| `GET` | `/docs` | Swagger UI generated by FastAPI |

### `GET /`

```json
{"service":"Cats vs Dogs Classifier API","version":"1.0.0","endpoints":{"health":"/health","models":"/models","predict":"POST /predict","docs":"/docs"}}
```

### `GET /health`

Actual response with both models loaded:

```json
{
  "status": "ok",
  "all_models_available": true,
  "models_loaded": 2,
  "models_total": 2,
  "device": "cuda",
  "cuda_available": true,
  "gpu": "NVIDIA GeForce MX450",
  "python": "3.13.14",
  "torch": "2.14.1+cu126",
  "torchvision": "0.29.1+cu126",
  "models": {
    "cnn": {
      "display_name": "CNN (from scratch)",
      "available": true,
      "checkpoint": "<STORAGE_ROOT>\\models\\cnn_model.pth",
      "device": "cuda",
      "classes": ["Cat", "Dog"],
      "test_accuracy": 0.866738,
      "f1_macro": 0.866409,
      "error": null
    },
    "vgg16": {
      "display_name": "VGG16 (transfer learning)",
      "available": true,
      "checkpoint": "<STORAGE_ROOT>\\models\\vgg_model.pth",
      "device": "cuda",
      "classes": ["Cat", "Dog"],
      "test_accuracy": 0.986674,
      "f1_macro": 0.986674,
      "error": null
    }
  },
  "metrics_evaluated_at": "2026-12-26T18:05:38+00:00"
}
```

`<STORAGE_ROOT>` is a placeholder for the resolved storage root; in the recorded run it was `D:\Cats_vs_Dogs_storage`.

Status semantics (actual implementation in `main.py`):

- `status` is `"ok"` whenever **at least one** model is loaded and `"unavailable"` when none is loaded. A missing checkpoint for one model does not disable the other model and does not change overall `status`.
- `all_models_available` is `true` only when every model is loaded; `models_loaded` / `models_total` give the count.
- Each model entry has `available`, `device`, `classes`, `error` and the test metrics read from `<STORAGE_ROOT>\outputs\eval_metrics.json` (or `null` if evaluation has not been run or the file is missing).

### `GET /models`

```json
{
  "cnn":   {"display_name": "CNN (from scratch)",     "available": true, "error": null},
  "vgg16": {"display_name": "VGG16 (transfer learning)", "available": true, "error": null}
}
```

### `POST /predict`

Multipart form fields:

| Field | Type | Required | Description |
|---|---|---|---|
| `file` | file | yes | Image file. Allowed extensions: `.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`; maximum 10 MB and 50,000,000 pixels |
| `model` | text | no (default `cnn`) | Model key: `cnn`, `vgg16` (alias `vgg`), case-insensitive |

The image is decoded with Pillow, converted to RGB, resized and normalized with the exact transform used in training for the selected model. Latency `inference_ms` includes preprocessing and the forward pass; it varies between calls (the first request after startup is slower due to CUDA warm-up). Inference calls are serialized by a global lock in the backend, which keeps concurrent requests safe.

**Example — `curl.exe` (tested):**

```powershell
curl.exe -X POST "http://127.0.0.1:8000/predict" -F "file=@sample_images\sample_dog.jpg" -F "model=cnn"
```

**Example — actual response (CNN, `sample_dog.jpg`):**

```json
{
  "model": "cnn",
  "display_name": "CNN (from scratch)",
  "predicted_class": "Dog",
  "confidence": 0.910006,
  "confidence_percent": 91.0,
  "probabilities": {"Cat": 0.089994, "Dog": 0.910006},
  "device": "cuda",
  "filename": "sample_dog.jpg",
  "inference_ms": 14.68
}
```

Actual responses observed for the sample images (probabilities are softmax outputs rounded to 6 decimals, so extreme values display as `0.0` / `1.0`):

| Model | Image | Predicted | Confidence | Probabilities (Cat / Dog) | `inference_ms` in that call |
|---|---|---|---|---|---|
| `cnn` | `sample_cat.jpg` | Cat | 100.00% | 1.0 / 0.0 | 1000.79 (first call after startup, includes warm-up) |
| `cnn` | `sample_dog.jpg` | Dog | 91.00% | 0.089994 / 0.910006 | 14.68 |
| `vgg16` | `sample_cat.jpg` | Cat | 100.00% | 1.0 / 0.0 | 136.42 |
| `vgg16` | `sample_dog.jpg` | Dog | 100.00% | 0.0 / 1.0 | 41.98 |

`inference_ms` is measured around the inference lock and includes the forward pass (and any waiting for the lock); it varies from call to call, and the first call after startup is slower while CUDA warms up.

A Python client example (pattern used in `scripts\test_api.py`):

```python
import requests

# run from the repository root
with open("sample_images/sample_cat.jpg", "rb") as f:
    response = requests.post(
        "http://127.0.0.1:8000/predict",
        files={"file": ("sample_cat.jpg", f, "image/jpeg")},
        data={"model": "vgg16"},
        timeout=120,
    )
print(response.json())   # predicted_class, confidence, probabilities, device, inference_ms ...
```

**Error handling**

| Situation | HTTP status | Response detail (example) |
|---|---|---|
| Unknown model name | `400` | `Unknown model 'resnet50'. Choose one of: cnn, vgg16.` |
| Unsupported file extension, or no extension | `400` | `Unsupported file type '.txt'. Allowed: jpg, jpeg, png, bmp, webp.` |
| Empty file | `400` | `Uploaded file is empty.` |
| Corrupted / unreadable image | `400` | `Invalid or corrupted image: UnidentifiedImageError: …` |
| File larger than 10 MB | `413` | `Image is too large (… MB). Maximum size is 10 MB.` |
| Image larger than 50,000,000 pixels | `413` | `Image resolution … is too large. Maximum is 50,000,000 pixels.` |
| Missing `file` form field | `422` | FastAPI/Pydantic validation error |
| Selected model is not loaded (missing/broken checkpoint) | `503` | `Model 'vgg16' is not available: Checkpoint not found: …` |
| CUDA out of memory during inference | `503` | `CUDA out of memory during inference. Free GPU memory or restart the backend with CATS_DOGS_DEVICE=cpu.` |
| Unexpected inference failure | `500` | `Inference failed: <ExceptionType>: <message>` |

Startup behaviour: each model is loaded independently at startup. If a checkpoint is missing or fails to load, the error is recorded for that model (`/health` shows `available: false` and the error), `/predict` returns `503` only for that model, and the other model keeps working. Class order is taken from `<STORAGE_ROOT>\data\train` when that folder exists (otherwise `Cat`, `Dog`), overridden by `<STORAGE_ROOT>\models\*_meta.json` when the metadata file exists (a mismatch is logged). Models are loaded with `strict=True` and `weights_only=True`, and a forward-pass probe verifies the output shape. The backend is intended to be bound to localhost for local use and has no authentication.

---

## 13. Evaluation results and comparison

### 13.1 Protocol

- **Test set:** `<STORAGE_ROOT>\data\test` — **3,752 images** (1,876 Cat + 1,876 Dog), never used for training or checkpoint selection.
- **Checkpoints:** `<STORAGE_ROOT>\models\cnn_model.pth` (best CNN validation epoch 10) and `<STORAGE_ROOT>\models\vgg_model.pth` (best VGG16 validation epoch 4), loaded with `strict=True`.
- **Preprocessing:** identical to training (section 3.3). Evaluation batch sizes: CNN 32, VGG16 8 (smaller for the 2 GB GPU; automatic halving on CUDA OOM is implemented but was not needed).
- **Class-order verification:** `class_to_idx = {'Cat': 0, 'Dog': 1}` was checked across the `train`, `val` and `test` folders, both `ImageFolder` datasets and both `*_meta.json` files before any metric was computed; any mismatch would abort evaluation.
- **Metrics:** accuracy, macro / weighted / per-class precision, recall and F1-score, classification report and confusion matrix computed with scikit-learn on the full test set (`<STORAGE_ROOT>\outputs\eval_metrics.json`, `<STORAGE_ROOT>\outputs\eval_report.txt`; tracked copies in [`outputs/`](outputs/)). The evaluation is deterministic: re-running `eval.py` produced bit-identical metrics. The final recorded run took 35.0 s (CNN) and 229.9 s (VGG16) on the MX450; `eval_metrics.json` reports `errors: []`.
- **Reported values:** validation accuracy and test accuracy are kept separate throughout. Values are shown rounded to 4 decimals (6-decimal exact values are stored in `eval_metrics.json`).

### 13.2 Overall comparison

| Metric | CNN (from scratch) | VGG16 (transfer learning) |
|---|---|---|
| Best **validation** accuracy (history) | 0.8650 · **86.50%** (epoch 10) | 0.9888 · **98.88%** (epoch 4) |
| **Test accuracy** | **0.8667 · 86.67%** | **0.9867 · 98.67%** |
| Correct / total on test | **3,252 / 3,752** | **3,702 / 3,752** |
| Test precision (macro) | 0.8704 | 0.9867 |
| Test recall (macro) | 0.8667 | 0.9867 |
| Test F1-score (macro) | 0.8664 | 0.9867 |
| Test precision (weighted) | 0.8704 | 0.9867 |
| Test recall (weighted) | 0.8667 | 0.9867 |
| Test F1-score (weighted) | 0.8664 | 0.9867 |
| Test errors | 500 | 50 |
| Training time | 7.7 min | 37.9 min |
| Input size | 128 × 128 | 224 × 224 |
| Parameters (trainable / total) | 8,482,626 / 8,482,626 | 6,423,298 / 21,137,986 |
| Test accuracy gap (VGG16 − CNN) | — | **+0.1199 (+11.99 percentage points)** |

### 13.3 Classification reports

**CNN — test classification report**

| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| Cat | 0.8337 | 0.9163 | 0.8730 | 1,876 |
| Dog | 0.9071 | 0.8172 | 0.8598 | 1,876 |
| **Accuracy** | | | **0.8667** | 3,752 |
| **Macro average** | **0.8704** | **0.8667** | **0.8664** | 3,752 |
| **Weighted average** | 0.8704 | 0.8667 | 0.8664 | 3,752 |

**VGG16 — test classification report**

| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| Cat | 0.9898 | 0.9835 | 0.9866 | 1,876 |
| Dog | 0.9836 | 0.9899 | 0.9867 | 1,876 |
| **Accuracy** | | | **0.9867** | 3,752 |
| **Macro average** | **0.9867** | **0.9867** | **0.9867** | 3,752 |
| **Weighted average** | 0.9867 | 0.9867 | 0.9867 | 3,752 |

Exact 6-decimal per-class values stored in `eval_metrics.json`: CNN Cat P 0.833657 / R 0.916311 / F1 0.873032; Dog P 0.907101 / R 0.817164 / F1 0.859787. VGG16 Cat P 0.989807 / R 0.983475 / F1 0.986631; Dog P 0.983581 / R 0.989872 / F1 0.986716. Macro precision/recall/F1: CNN 0.870379 / 0.866738 / 0.866409; VGG16 0.986694 / 0.986674 / 0.986674. Weighted averages are identical to macro averages because the test set has equal support (1,876 each) per class.

### 13.4 Confusion matrices

Rows = true class, columns = predicted class, order `[Cat, Dog]` (`scikit-learn.confusion_matrix` convention):

**CNN — test confusion matrix**

| | Predicted Cat | Predicted Dog | Total |
|---|---|---|---|
| **True Cat** | **1,719** | 157 | 1,876 |
| **True Dog** | 343 | **1,533** | 1,876 |
| **Total** | 2,062 | 1,690 | 3,752 |

**VGG16 — test confusion matrix**

| | Predicted Cat | Predicted Dog | Total |
|---|---|---|---|
| **True Cat** | **1,845** | 31 | 1,876 |
| **True Dog** | 19 | **1,857** | 1,876 |
| **Total** | 1,864 | 1,888 | 3,752 |

- CNN: 157 cats misclassified as dogs (8.37% of cats) and 343 dogs misclassified as cats (18.28% of dogs) — 500 errors in total. Its Cat recall (0.9163) is much higher than its Dog recall (0.8172), i.e. the model leans towards predicting Cat.
- VGG16: 31 cats misclassified as dogs (1.65%) and 19 dogs misclassified as cats (1.01%) — 50 errors in total, balanced across classes.

### 13.5 Training history (validation vs training)

| Epoch | CNN train acc | CNN val acc | VGG16 train acc | VGG16 val acc |
|---|---|---|---|---|
| 1 | 0.6737 | 0.7543 | 0.9679 | 0.9832 |
| 2 | 0.7643 | 0.7780 | 0.9769 | 0.9880 |
| 3 | 0.8052 | 0.8103 | 0.9816 | 0.9883 |
| 4 | 0.8327 | 0.8372 | 0.9822 | **0.9888** (best, saved) |
| 5 | 0.8535 | 0.8573 | 0.9836 | 0.9875 |
| 6 | 0.8758 | 0.8615 | — | — |
| 7 | 0.8911 | 0.8637 | — | — |
| 8 | 0.9040 | 0.8541 | — | — |
| 9 | 0.9171 | 0.8618 | — | — |
| 10 | 0.9294 | **0.8650** (best, saved) | — | — |

Losses and full precision histories are in `outputs\cnn_history.json` and `outputs\vgg_history.json`.

### 13.6 Charts and artifacts

The small evaluation artifacts are tracked in the repository under [`outputs/`](outputs/); `scripts\eval.py` writes the same files to `<STORAGE_ROOT>\outputs\`.

| Artifact (in `outputs/`) | Content |
|---|---|
| `cnn_curves.png` | CNN training/validation loss and accuracy over 10 epochs |
| `vgg_curves.png` | VGG16 training/validation loss and accuracy over 5 epochs |
| `cnn_confusion.png` | CNN test confusion matrix heatmap |
| `vgg_confusion.png` | VGG16 test confusion matrix heatmap |
| `comparison.png` | CNN vs VGG16 test accuracy bar chart (0.8667 vs 0.9867) |
| `eval_metrics.json` | Full metrics, per-class values, confusion matrices, classification reports, class-order checks, timings |
| `eval_report.txt` | Human-readable evaluation report |
| `data_manifest.json` | Dataset validation, split counts and split-list hashes |
| `cnn_history.json`, `vgg_history.json` | Per-epoch training/validation loss and accuracy |

Run logs (`*.log`) were written to the storage root during development and are **not** committed to the repository.

### 13.7 Key observations

- VGG16 reaches **98.67%** test accuracy, **+11.99 percentage points** above the from-scratch CNN (86.67%).
- Validation and test accuracy agree closely for both models: CNN 86.50% validation vs 86.67% test (+0.17 pp); VGG16 98.88% validation vs 98.67% test (−0.21 pp). No test leakage was involved; test images were never used for checkpoint selection.
- The CNN starts overfitting after about epoch 6: training accuracy climbs to 92.94% while validation accuracy peaks at 86.50% (epoch 10); validation loss rises from 0.3265 (epoch 6) to 0.3755 (epoch 10). Its errors are skewed (Cat recall 0.9163 vs Dog recall 0.8172).
- VGG16 learns quickly from frozen features: validation accuracy is already 98.32% after epoch 1, peaks at 98.88% at epoch 4 and stays at 98.75% at epoch 5. Its errors are low and balanced (31 Cat→Dog, 19 Dog→Cat).
- The comparison reflects the whole configuration as trained (pretrained weights, deeper 16-layer backbone, 224×224 input vs from-scratch training of a small 3-conv network at 128×128); it is not an isolated test of a single factor.

---

## 14. Screenshots of the application

All screenshots were captured from the live Streamlit application in a browser while the FastAPI backend served both checkpoints on CUDA (no mocked data). Full-resolution files are in [`screenshots/`](screenshots/) (540 × 838 px each).

| Home page — uploader and overview | Sidebar — backend online, both models ready, test accuracies |
|:---:|:---:|
| <img src="screenshots/ui_01_home.png" width="300" alt="Home page of the Cats vs Dogs app"> | <img src="screenshots/ui_02_sidebar_both_models.png" width="300" alt="Sidebar showing both models available"> |
| **CNN — `sample_cat.jpg` → Cat, 100.00% confidence (cuda)** | **CNN — `sample_dog.jpg` → Dog, 91.00% confidence (cuda)** |
| <img src="screenshots/ui_03_cnn_cat.png" width="300" alt="CNN prediction Cat 100%"> | <img src="screenshots/ui_06_cnn_dog.png" width="300" alt="CNN prediction Dog 91%"> |
| **VGG16 — `sample_cat.jpg` → Cat, 100.00% confidence (cuda)** | **VGG16 — `sample_dog.jpg` → Dog, 100.00% confidence (cuda)** |
| <img src="screenshots/ui_04_vgg_cat.png" width="300" alt="VGG16 prediction Cat 100%"> | <img src="screenshots/ui_05_vgg_dog.png" width="300" alt="VGG16 prediction Dog 100%"> |
| **Invalid upload — corrupt `.jpg` rejected with a clear error** | **Unsupported format — `.txt` rejected by the uploader** |
| <img src="screenshots/ui_07_invalid_corrupt_jpg.png" width="300" alt="Corrupt JPG error"> | <img src="screenshots/ui_08_unsupported_txt.png" width="300" alt="Unsupported TXT error"> |
| **Backend stopped — sidebar shows Backend offline with details and start hint** | **Classify while backend is offline — graceful error in the result panel** |
| <img src="screenshots/ui_09_backend_offline.png" width="300" alt="Backend offline sidebar"> | <img src="screenshots/ui_10_backend_offline_predict_error.png" width="300" alt="Prediction error with backend offline"> |

The prediction result cards display the predicted class, confidence percentage, both class probabilities, the selected model, device and inference latency. Latency values shown in the screenshots and API examples vary between calls and should not be read as benchmarks: the first request after startup is dominated by CUDA warm-up, while warm single-image requests on the MX450 are typically tens of milliseconds for CNN and roughly 0.04–0.14 s for VGG16 in the recorded sample calls.

---

## 15. Limitations and possible future improvements

### 15.1 Limitations

- **Closed-set binary task.** The models only know Cat and Dog; an image of another animal or object is forced into one of the two classes, possibly with high confidence. No out-of-distribution rejection is implemented.
- **Dataset scope.** Training and evaluation use the Kaggle/PetImages distribution only, with a single 70/15/15 split (seed 42). No k-fold cross-validation, multiple seeds or statistical significance tests were performed; results describe this split.
- **Hardware constraint.** The 2 GB MX450 required VGG16 batch size 4 instead of the original 16 (and evaluation batch size 8 instead of 32). This changes optimization dynamics slightly relative to the original plan and makes training times hardware-specific (7.7 min CNN, 37.9 min VGG16).
- **VGG16 is frozen, not fine-tuned.** Only the new classifier was trained; unfreezing some convolutional blocks could improve accuracy further but would cost much more memory and time and was outside the original methodology.
- **CNN underfits / mildly overfits.** The from-scratch CNN was trained for exactly 10 epochs with a fixed learning rate and minimal augmentation; training accuracy (92.94%) exceeds validation accuracy (86.50%) and Dog recall is noticeably lower than Cat recall.
- **Comparison as configured.** VGG16 differs from the CNN in weights (pretrained), depth, input resolution and training cost; the measured +11.99 pp gap is the result of the complete configurations, not of one isolated variable.
- **Local, single-user web app.** The backend is meant for `127.0.0.1`, has no authentication, HTTPS, rate limiting or request queue beyond a global inference lock; it was tested with only one desktop browser session and small concurrency checks (16 concurrent requests across 8 threads plus 6 sequential alternating requests), not production load. A per-model CPU fallback is implemented but was not exercised in live testing because CUDA worked.
- **Confidence is not calibrated.** Softmax probabilities are used directly; the low-confidence warning below 60% in the UI is a heuristic, not a validated uncertainty measure.
- **Slight nuisance warning.** A few dataset JPEGs trigger a harmless Pillow `TiffImagePlugin … Truncated File Read` warning; those images decode correctly (the two 0-byte corrupt files were removed before splitting).
- **No statistical uncertainty.** Metrics are point estimates on 3,752 test images; confidence intervals/error bars are not reported.

### 15.2 Possible future improvements

- **Fine-tune VGG16** (unfreeze deeper conv blocks with a smaller learning rate, or use discriminative learning rates) and compare against frozen feature extraction.
- **Compare additional architectures** such as ResNet50, EfficientNet or ConvNeXt, still under the 2 GB VRAM budget (using mixed precision / gradient checkpointing).
- **Improve the CNN** with stronger augmentation (random crops, rotation, colour jitter), batch normalization, early stopping, learning-rate scheduling and dropout tuning, or train it for more epochs.
- **Stronger evaluation:** k-fold cross-validation or multiple seeds, confidence intervals, calibration curves, threshold tuning and a held-out robustness test on external images.
- **Add explainability:** Grad-CAM or saliency maps in the UI to show which image regions drive each prediction.
- **Out-of-distribution handling:** train/validate a third "other" class or add a calibrated confidence threshold that rejects uncertain inputs instead of forcing Cat/Dog.
- **Production hardening:** Docker packaging, configurable CORS/host binding, auth/HTTPS, request limits, health checks, structured logging, automated tests in CI, and model optimisations such as ONNX or quantization.
- **UI features:** side-by-side prediction of both models on one image, batch prediction, drag-and-drop mobile layout, and optional camera capture.

---

## 16. Verification and reproducibility

### 16.1 Changes relative to the original scripts

`scripts\originals\` keeps the untouched original reference scripts (`train_cnn.py`, `train_vgg16.py`, `eval.py`). The working scripts preserve the original model architectures, input sizes, normalization, loss functions, optimizers, learning rates, epoch counts and the train/validation idea. The changes below were made for reproducibility, the 2 GB GPU and the web application.

| Script | Change | Reason |
|---|---|---|
| all | Paths resolved from `config.py` to the storage root (`STORAGE_ROOT`, default `D:\Cats_vs_Dogs_storage`, overridable with `CATS_DOGS_STORAGE`); `TORCH_HOME` set to `<STORAGE_ROOT>\torch_cache` if not already set | Scripts work from any directory; keeps large files out of the repository and caches the pretrained weights used for training |
| `train_vgg16.py` | Batch size 16 → 4 (automatic halving on CUDA OOM) | 2 GB MX450 VRAM cannot hold batch 16 at 224×224; no OOM occurred at batch 4 |
| `train_cnn.py`, `train_vgg16.py` | Atomic best/last checkpointing, JSON history/meta, skip-if-valid, `--resume`, `--force`, `--cpu`, forward-pass check, OOM handling, `cudnn.benchmark` on CUDA, Windows DataLoader settings (`num_workers=2`, `pin_memory`, persistent workers) | Safe resume, no accidental retraining of valid checkpoints, reproducible metadata, graceful behaviour on limited VRAM |
| `eval.py` | Checkpoints loaded from `<STORAGE_ROOT>\models\` read-only; histories/plots written to `<STORAGE_ROOT>\outputs\`; separate CNN/VGG16 batch sizes (32 / 8 with OOM fallback); class order read from folders + training metadata instead of hard-coded; accuracy + macro/weighted/per-class P/R/F1 + confusion matrix saved to `eval_metrics.json` / `eval_report.txt`; y-axis headroom added to the comparison chart so value labels are not clipped | Fixes hard-coded paths/class order and VRAM risk; produces complete, auditable metrics |
| new | `main.py` (FastAPI), `app.py` (Streamlit), `test_api.py`, `prepare_data.py`, `config.py`, `smoke_test.py`, `build_report.py`, `requirements.txt`, `.streamlit\config.toml` | Serving, data preparation, verification and documentation deliverables |

No change was made to the model architectures, input resolutions, normalization, optimizer, learning rate, loss function or epoch counts. The only methodology adjustment is the VGG16 batch size.

### 16.2 Verification performed

| Area | Check and result |
|---|---|
| Dataset | 25,000 raw images validated; 2 zero-byte files removed; **24,998 usable**; splits 17,498 / 3,748 / 3,752; `train ∩ val = train ∩ test = val ∩ test = ∅`; union = 24,998 unique images; corrupt files absent from every split; idempotent re-run detected matching outputs and skipped copying |
| Checkpoints | `cnn_model.pth` strict load (10 tensors, 8,482,626 params); `vgg_model.pth` strict load (30 tensors, 21,137,986 params; 6,423,298 trainable); `vgg_last.pth` model + Adam state load (epoch 5, step 21,875 = 5 × 4,375); SHA-256 unchanged before/after evaluation and live testing (`cnn_model.pth` `2a78a890…bc21a8`, `vgg_model.pth` `e8c3b26f…e7c1f5`) |
| Training | CNN 10/10 epochs in 7.7 min, best validation accuracy 0.864995 at epoch 10; VGG16 5/5 epochs in 37.9 min, best validation accuracy 0.988794 at epoch 4; no CUDA OOM; `--resume` with 5 of 5 epochs completed is a no-op and touches no files |
| Evaluation | Independent test set of 3,752 images evaluated for both models; class order verified as `{'Cat': 0, 'Dog': 1}`; metrics recomputed independently from the confusion matrices match the stored values; re-running `eval.py` reproduced identical metrics; **errors: none** |
| API | `test_api.py --require-cnn --require-vgg` passed **53 / 53** checks; response probabilities matched direct CPU inference from the same checkpoints to within 2.4e-7 for all four model × sample-image combinations; PNG/BMP/WEBP/JPG accepted; fake/corrupt/unsupported/empty files rejected with HTTP 400; >10 MB → 413; missing `file` → 422; 16 concurrent requests across 8 threads alternating models (16/16 correct) and 6 sequential alternating requests all correct; `model` missing defaults to `cnn`; alias `vgg` → `vgg16`; case-insensitive |
| GPU / switching | With both models loaded on CUDA, `nvidia-smi` reported 274–394 MiB of 2,048 MiB in use; memory stayed constant across CNN/VGG16 predictions and the 16 concurrent + 6 sequential alternating requests (no growth); GPU utilisation returned to 0% after requests |
| Web UI (real browser) | Sidebar showed Backend online + both models ready with test accuracies; CNN and VGG16 each predicted the cat and dog sample images correctly in the browser; switching models reset the result panel appropriately; corrupt `.jpg` showed a clear error; `.txt` rejected by the uploader; with the backend stopped the sidebar showed Backend offline and classifying showed a clear "Cannot reach the backend" message; after restarting the backend, reload showed both models online and VGG16 classification worked again |
| Server logs | No tracebacks and no HTTP 500 responses during API and UI testing (PowerShell `NativeCommandError` lines are wrapper noise from normal stderr logging) |
| Documentation checks | README commands tested against the live project: backend/frontend start commands, `curl.exe` prediction, `test_api.py`, smoke test, and training scripts' skip-if-valid path |

Verification logs were written to `<STORAGE_ROOT>\outputs\` during development (`smoke_test.log`, `prepare_data.log`, `prepare_data_rerun.log`, `cnn_train.log`, `vgg16_train.log`, `eval.log`, `test_api.log`, `verify_api_semantics.log`, `api.log`, `streamlit.log`). Logs are not committed to the repository; the tracked artifacts in `outputs/` are the metrics, histories, reports, manifest and charts listed in section 13.6.

### 16.3 Reproduction notes

- The dataset split is deterministic for seed 42 given the same archive; `data_manifest.json` records per-split list hashes for auditing.
- Evaluation is deterministic given the checkpoints: the metrics in `eval_metrics.json` were reproduced bit-for-bit on a second run. Wall-clock evaluation and inference times naturally vary between runs.
- The training scripts set random seeds (`random`, NumPy, PyTorch, CUDA) for reproducibility, but `torch.backends.cudnn.benchmark = True` lets cuDNN choose kernels for speed; exact bitwise reproduction of a training run is therefore not guaranteed, and the saved checkpoints should be treated as the source of truth for the reported results.
- The model checkpoints and evaluation artifacts are frozen project results: do not use `--force`, and do not delete the checkpoints under `<STORAGE_ROOT>\models\` or the `eval_*` files under `<STORAGE_ROOT>\outputs\` unless intentionally retraining/re-evaluating.

---

*Dataset credit: Kaggle Cats and Dogs / PetImages archive (Microsoft-hosted download), originally popularised through the Dogs vs. Cats challenge. Built with PyTorch, torchvision, FastAPI, Streamlit, scikit-learn, matplotlib and Pillow.*
