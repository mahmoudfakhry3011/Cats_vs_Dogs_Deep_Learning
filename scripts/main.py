"""FastAPI backend for the Cats vs Dogs classifier.

Run from any directory:
    D:\\Cats_vs_Dogs_storage\\.venv\\Scripts\\python.exe main.py
    # or: ... -m uvicorn main:app --host 127.0.0.1 --port 8000   (from the scripts folder)

Endpoints:
    GET  /         basic service information
    GET  /health   backend + model availability
    GET  /models   available model keys
    POST /predict  multipart form: file=<image>, model=cnn|vgg16
"""
from __future__ import annotations

import argparse
import io
import logging
import sys
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import config as cfg  # noqa: E402  (import first: sets TORCH_HOME on D: and creates folders)
import torch
import torch.nn.functional as F
import torchvision
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

logger = logging.getLogger("catsdogs.api")

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 50_000_000
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

MODEL_SPECS = {
    "cnn": {
        "display_name": "CNN (from scratch)",
        "checkpoint": cfg.CNN_CHECKPOINT,
        "meta": cfg.CNN_META,
        "img_size": cfg.IMG_SIZE_CNN,
        "transform": cfg.cnn_eval_transform,
        "build": lambda: cfg.build_cnn(),
    },
    "vgg16": {
        "display_name": "VGG16 (transfer learning)",
        "checkpoint": cfg.VGG_CHECKPOINT,
        "meta": cfg.VGG_META,
        "img_size": cfg.IMG_SIZE_VGG,
        "transform": cfg.vgg_eval_transform,
        "build": lambda: cfg.build_vgg16(pretrained=False, freeze_features=True),
    },
}
MODEL_ALIASES = {"cnn": "cnn", "vgg16": "vgg16", "vgg": "vgg16"}

MODELS: dict[str, "LoadedModel"] = {}
MODEL_ERRORS: dict[str, str] = {}
DEVICE: Optional[torch.device] = None
INFERENCE_LOCK = threading.Lock()


class LoadedModel:
    def __init__(self, key, display_name, model, device, transform, classes, class_to_idx, checkpoint, meta):
        self.key = key
        self.display_name = display_name
        self.model = model
        self.device = device
        self.transform = transform
        self.classes = classes
        self.class_to_idx = class_to_idx
        self.checkpoint = checkpoint
        self.meta = meta or {}

    def predict(self, image: Image.Image) -> dict:
        tensor = self.transform(image).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            logits = self.model(tensor)
        probs = F.softmax(logits.float(), dim=1)[0].cpu().tolist()
        best_idx = max(range(len(probs)), key=lambda i: probs[i])
        confidence = float(probs[best_idx])
        return {
            "model": self.key,
            "display_name": self.display_name,
            "predicted_class": self.classes[best_idx],
            "confidence": round(confidence, 6),
            "confidence_percent": round(confidence * 100.0, 2),
            "probabilities": {cls: round(float(p), 6) for cls, p in zip(self.classes, probs)},
            "device": str(self.device),
        }


def folder_class_to_idx() -> dict[str, int]:
    """Alphabetical folder order, identical to torchvision.datasets.ImageFolder."""
    train_dir = cfg.DATA_DIR / "train"
    if train_dir.is_dir():
        names = cfg.class_names_from_folder(train_dir)
        if names:
            return {name: i for i, name in enumerate(names)}
    return {name: i for i, name in enumerate(cfg.CLASS_NAMES)}


def load_models() -> None:
    """Load both checkpoints; a missing/broken model is reported, never fatal."""
    global DEVICE
    if DEVICE is None:
        DEVICE = cfg.resolve_device()
    for key, spec in MODEL_SPECS.items():
        MODELS.pop(key, None)
        MODEL_ERRORS.pop(key, None)
        ckpt: Path = spec["checkpoint"]
        display = spec["display_name"]

        if not ckpt.exists():
            MODEL_ERRORS[key] = f"Checkpoint not found: {ckpt}"
            logger.warning("%s: %s", display, MODEL_ERRORS[key])
            continue

        try:
            # Class order: checkpoint metadata is authoritative, verified against train folders.
            class_to_idx = folder_class_to_idx()
            meta = None
            if spec["meta"].exists():
                meta = cfg.load_json(spec["meta"])
                meta_order = meta.get("class_to_idx")
                if isinstance(meta_order, dict) and meta_order:
                    meta_order = {str(k): int(v) for k, v in meta_order.items()}
                    if (cfg.DATA_DIR / "train").is_dir() and meta_order != class_to_idx:
                        logger.warning(
                            "%s: metadata class order %s differs from train folder order %s; using metadata",
                            display, meta_order, class_to_idx,
                        )
                    class_to_idx = meta_order
            classes = [name for name, _ in sorted(class_to_idx.items(), key=lambda kv: kv[1])]
            if len(classes) < 2:
                raise RuntimeError(f"invalid class order: {class_to_idx}")

            state = torch.load(ckpt, map_location="cpu", weights_only=True)
            model = spec["build"]()
            model.load_state_dict(state, strict=True)

            device = DEVICE
            try:
                model = model.to(device).eval()
                with torch.inference_mode():
                    probe = model(torch.zeros(1, 3, spec["img_size"], spec["img_size"], device=device))
                if tuple(probe.shape) != (1, len(classes)):
                    raise RuntimeError(f"unexpected output shape {tuple(probe.shape)}")
            except Exception as exc:
                if device.type != "cuda":
                    raise
                logger.warning("%s: failed on CUDA (%s: %s); falling back to CPU", display, type(exc).__name__, exc)
                cfg.cuda_cleanup()
                device = torch.device("cpu")
                model = spec["build"]()
                model.load_state_dict(state, strict=True)
                model = model.to(device).eval()

            MODELS[key] = LoadedModel(
                key=key,
                display_name=display,
                model=model,
                device=device,
                transform=spec["transform"](),
                classes=classes,
                class_to_idx=class_to_idx,
                checkpoint=str(ckpt),
                meta=meta,
            )
            logger.info("%s loaded from %s on %s (classes=%s)", display, ckpt, device, classes)
        except Exception as exc:
            MODEL_ERRORS[key] = f"Failed to load checkpoint {ckpt}: {type(exc).__name__}: {exc}"
            logger.exception("%s: %s", display, MODEL_ERRORS[key])
            cfg.cuda_cleanup()


def _eval_metrics_summary() -> dict:
    if not cfg.METRICS_PATH.exists():
        return {}
    try:
        m = cfg.load_json(cfg.METRICS_PATH)
        return {
            "evaluated_at": m.get("evaluated_at"),
            "models": {
                k: {"test_accuracy": v.get("accuracy"), "f1_macro": v.get("f1_macro")}
                for k, v in m.get("models", {}).items()
            },
        }
    except Exception:
        return {}


def health_payload() -> dict:
    metrics = _eval_metrics_summary()
    models_info = {}
    for key, spec in MODEL_SPECS.items():
        lm = MODELS.get(key)
        pinfo = metrics.get("models", {}).get(key, {})
        models_info[key] = {
            "display_name": spec["display_name"],
            "available": lm is not None,
            "checkpoint": str(spec["checkpoint"]),
            "device": str(lm.device) if lm else None,
            "classes": lm.classes if lm else None,
            "test_accuracy": pinfo.get("test_accuracy"),
            "f1_macro": pinfo.get("f1_macro"),
            "error": MODEL_ERRORS.get(key),
        }
    # Overall status only says whether the backend can serve predictions: a missing
    # checkpoint for one model never disables the other model. Availability is
    # reported per model below, and all_models_available tells whether every model is ready.
    loaded_count = len(MODELS)
    all_available = loaded_count == len(MODEL_SPECS)
    status = "ok" if loaded_count > 0 else "unavailable"
    cuda_ok = torch.cuda.is_available()
    return {
        "status": status,
        "all_models_available": all_available,
        "models_loaded": loaded_count,
        "models_total": len(MODEL_SPECS),
        "device": str(DEVICE) if DEVICE is not None else "uninitialized",
        "cuda_available": cuda_ok,
        "gpu": torch.cuda.get_device_name(0) if cuda_ok else None,
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "models": models_info,
        "metrics_evaluated_at": metrics.get("evaluated_at"),
    }


@asynccontextmanager
async def lifespan(_: FastAPI):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    logger.info("starting Cats vs Dogs API (storage=%s)", cfg.STORAGE_ROOT)
    load_models()
    yield
    MODELS.clear()
    cfg.cuda_cleanup()


app = FastAPI(
    title="Cats vs Dogs Classifier API",
    description="Compare a CNN trained from scratch with a VGG16 transfer-learning model.",
    version="1.0.0",
    lifespan=lifespan,
)


class PredictionResponse(BaseModel):
    model: str = Field(description="Requested model key: cnn or vgg16")
    display_name: str
    predicted_class: str
    confidence: float = Field(description="Probability of the predicted class (0-1)")
    confidence_percent: float = Field(description="Probability of the predicted class in percent")
    probabilities: dict[str, float]
    device: str
    filename: str
    inference_ms: float


@app.get("/")
def root():
    return {
        "service": "Cats vs Dogs Classifier API",
        "version": "1.0.0",
        "endpoints": {"health": "/health", "models": "/models", "predict": "POST /predict", "docs": "/docs"},
    }


@app.get("/health")
def health():
    return health_payload()


@app.get("/models")
def list_models():
    return {
        key: {
            "display_name": spec["display_name"],
            "available": key in MODELS,
            "error": MODEL_ERRORS.get(key),
        }
        for key, spec in MODEL_SPECS.items()
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(file: UploadFile = File(...), model: str = Form("cnn")):
    requested = (model or "").strip().lower()
    key = MODEL_ALIASES.get(requested)
    if key is None:
        raise HTTPException(status_code=400, detail=f"Unknown model '{model}'. Choose one of: cnn, vgg16.")

    loaded = MODELS.get(key)
    if loaded is None:
        reason = MODEL_ERRORS.get(key, "model is not loaded")
        raise HTTPException(status_code=503, detail=f"Model '{key}' is not available: {reason}")

    filename = file.filename or "upload"
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext or '(none)'}'. Allowed: jpg, jpeg, png, bmp, webp.",
        )

    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    try:
        file.file.close()
    except Exception:
        pass
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Image is too large ({len(data) / 1e6:.1f} MB). Maximum size is {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.",
        )

    try:
        with Image.open(io.BytesIO(data)) as probe:
            width, height = probe.size
            if width < 1 or height < 1:
                raise ValueError("invalid image dimensions")
            if width * height > MAX_IMAGE_PIXELS:
                raise HTTPException(
                    status_code=413,
                    detail=f"Image resolution {width}x{height} is too large. Maximum is {MAX_IMAGE_PIXELS:,} pixels.",
                )
            probe.verify()
        with Image.open(io.BytesIO(data)) as img:
            img.load()
            rgb = img.convert("RGB")
    except HTTPException:
        raise
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError, SyntaxError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid or corrupted image: {type(exc).__name__}: {exc}")

    t0 = time.perf_counter()
    try:
        with INFERENCE_LOCK:
            result = loaded.predict(rgb)
    except Exception as exc:
        if cfg.is_oom_error(exc):
            cfg.cuda_cleanup()
            raise HTTPException(
                status_code=503,
                detail="CUDA out of memory during inference. Free GPU memory or restart the backend with CATS_DOGS_DEVICE=cpu.",
            )
        logger.exception("inference failed for model=%s file=%s", key, filename)
        raise HTTPException(status_code=500, detail=f"Inference failed: {type(exc).__name__}: {exc}")

    result["filename"] = filename
    result["inference_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Cats vs Dogs FastAPI backend")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
