"""Evaluate the trained CNN and VGG16 on the independent test set.

Preserved from the original eval.py:
  * same model definitions, preprocessing, accuracy / classification report /
    confusion matrix logic, learning-curve plots and comparison bar chart
Fixed for this project:
  * checkpoints loaded from the models dir, histories/plots written to outputs
  * separate CNN / VGG16 batch sizes (VGG16: 8 to fit 2 GB VRAM)
  * class order read from the dataset + training metadata instead of hardcoding
  * macro/weighted precision/recall/F1 + per-class metrics saved to JSON
"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import config as cfg  # noqa: E402  (import first: sets TORCH_HOME on D:)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torchvision  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torchvision import datasets  # noqa: E402

MODEL_SPECS = {
    "cnn": {
        "display": "CNN",
        "short": "cnn",
        "checkpoint": cfg.CNN_CHECKPOINT,
        "meta": cfg.CNN_META,
        "history": cfg.CNN_HISTORY,
        "transform": cfg.cnn_eval_transform,
        "build": lambda: cfg.build_cnn(),
        "default_batch": cfg.CNN_EVAL_BATCH_SIZE,
    },
    "vgg16": {
        "display": "VGG16",
        "short": "vgg",
        "checkpoint": cfg.VGG_CHECKPOINT,
        "meta": cfg.VGG_META,
        "history": cfg.VGG_HISTORY,
        "transform": cfg.vgg_eval_transform,
        "build": lambda: cfg.build_vgg16(pretrained=False, freeze_features=True),
        "default_batch": cfg.VGG_EVAL_BATCH_SIZE,
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate CNN and VGG16 on the Cats vs Dogs test set")
    parser.add_argument("--batch-size-cnn", type=int, default=cfg.CNN_EVAL_BATCH_SIZE)
    parser.add_argument("--batch-size-vgg", type=int, default=cfg.VGG_EVAL_BATCH_SIZE)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--cpu", action="store_true", help="force CPU execution")
    return parser.parse_args()


def r6(value) -> float:
    return round(float(value), 6)


def evaluate_model(model, dataset, batch_size, display, device, num_workers):
    """Run inference; halve the batch size and retry on CUDA OOM."""
    while True:
        loader = cfg.make_loader(dataset, batch_size, shuffle=False, num_workers=num_workers, device=device)
        y_true, y_pred = [], []
        try:
            with torch.no_grad():
                for images, labels in loader:
                    images = images.to(device, non_blocking=True)
                    out = model(images)
                    y_pred.extend(out.argmax(1).cpu().numpy().tolist())
                    y_true.extend(labels.numpy().tolist())
            return np.array(y_true), np.array(y_pred), batch_size
        except Exception as exc:
            if not cfg.is_oom_error(exc) or batch_size <= 1:
                raise
            del loader
            cfg.cuda_cleanup()
            batch_size = max(1, batch_size // 2)
            print(f"[oom] {display} evaluation batch size reduced to {batch_size}", flush=True)


def plot_curves(short_name: str, display_name: str, history_path: Path, out_path: Path) -> None:
    h = cfg.load_json(history_path)
    for key in cfg.HISTORY_KEYS:
        if key not in h:
            raise ValueError(f"{history_path} is missing '{key}'")
    epochs = range(1, len(h["train_loss"]) + 1)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    a1.plot(epochs, h["train_loss"], "o-", label="train")
    a1.plot(epochs, h["val_loss"], "o-", label="validation")
    a1.set_title(f"{display_name} loss")
    a1.set_xlabel("epoch")
    a1.legend()
    a1.grid(True, alpha=.3)
    a2.plot(epochs, h["train_acc"], "o-", label="train")
    a2.plot(epochs, h["val_acc"], "o-", label="validation")
    a2.set_title(f"{display_name} accuracy")
    a2.set_xlabel("epoch")
    a2.legend()
    a2.grid(True, alpha=.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def history_summary(history_path: Path):
    if not history_path.exists():
        return None, None
    h = cfg.load_json(history_path)
    accs = h.get("val_acc", [])
    if not accs:
        return None, None
    best = max(accs)
    return r6(best), int(accs.index(best) + 1)


def main() -> int:
    args = parse_args()
    device = cfg.resolve_device(force_cpu=args.cpu)
    print("=" * 70, flush=True)
    print("Cats vs Dogs - test-set evaluation", flush=True)
    print(f"device : {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""), flush=True)
    print(f"torch  : {torch.__version__} | torchvision {torchvision.__version__}", flush=True)
    print(f"test   : {cfg.DATA_DIR / 'test'}", flush=True)
    print("=" * 70, flush=True)

    test_dir = cfg.DATA_DIR / "test"
    if not test_dir.is_dir():
        print(f"[error] missing test dataset folder {test_dir}. Run prepare_data.py first.", flush=True)
        return 1

    # ---- Verify class order against train/val folders and training metadata ----
    class_checks = {}
    class_to_idx = None
    for split in ("train", "val", "test"):
        split_dir = cfg.DATA_DIR / split
        if not split_dir.is_dir():
            print(f"[error] missing dataset folder {split_dir}. Run prepare_data.py first.", flush=True)
            return 1
        names = cfg.class_names_from_folder(split_dir)
        class_checks[split] = names
        if class_to_idx is None:
            class_to_idx = {name: i for i, name in enumerate(names)}
        elif names != class_checks["train"]:
            raise RuntimeError(f"Class order mismatch between train and {split}: {class_checks['train']} vs {names}")

    classes = [name for name, _ in sorted(class_to_idx.items(), key=lambda kv: kv[1])]
    test_images = sum(sum(1 for p in (test_dir / cls).iterdir() if p.is_file()) for cls in classes)
    print(f"class order (verified on train/val/test folders): {class_to_idx}", flush=True)
    print("test images:", test_images, flush=True)

    for key, spec in MODEL_SPECS.items():
        if spec["meta"].exists():
            meta = cfg.load_json(spec["meta"])
            meta_order = meta.get("class_to_idx")
            if meta_order != class_to_idx:
                raise RuntimeError(
                    f"{spec['display']} was trained with class order {meta_order}, "
                    f"but the test set uses {class_to_idx}."
                )
            class_checks[f"{key}_meta"] = meta_order
            print(f"{spec['display']} training class order matches: {meta_order}", flush=True)
        else:
            print(f"[warn] {spec['meta']} not found; relying on folder class order only", flush=True)

    metrics = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "test_dir": str(test_dir),
        "class_to_idx": class_to_idx,
        "classes": classes,
        "class_order_verified": True,
        "class_order_checks": class_checks,
        "models": {},
        "comparison": {},
        "errors": [],
    }
    report_lines = [
        "Cats vs Dogs - evaluation report",
        f"evaluated_at: {metrics['evaluated_at']}",
        f"device: {device}" + (f" ({metrics['gpu']})" if metrics["gpu"] else ""),
        f"torch: {torch.__version__} | torchvision: {torchvision.__version__}",
        f"test dir: {test_dir}",
        f"class_to_idx: {class_to_idx}",
        "",
    ]

    accuracies = {}
    durations = {}

    for key, spec in MODEL_SPECS.items():
        display, short = spec["display"], spec["short"]
        ckpt: Path = spec["checkpoint"]
        print(f"\n----- {display}: {ckpt} -----", flush=True)
        if not ckpt.exists():
            msg = f"{display} checkpoint not found: {ckpt}"
            print(f"[error] {msg}", flush=True)
            metrics["errors"].append(msg)
            report_lines.append(f"[MISSING] {msg}\n")
            continue

        t0 = time.time()
        try:
            ds = datasets.ImageFolder(str(test_dir), spec["transform"]())
            if ds.class_to_idx != class_to_idx:
                raise RuntimeError(f"test ImageFolder class_to_idx {ds.class_to_idx} != expected {class_to_idx}")
            if len(ds) != test_images:
                raise RuntimeError(f"test ImageFolder has {len(ds)} images but folder scan found {test_images}")

            model = spec["build"]()
            state = torch.load(ckpt, map_location=device, weights_only=True)
            model.load_state_dict(state, strict=True)
            model = model.to(device).eval()

            batch_size = args.batch_size_cnn if key == "cnn" else args.batch_size_vgg
            y_true, y_pred, used_bs = evaluate_model(model, ds, batch_size, display, device, args.num_workers)
            del model
            cfg.cuda_cleanup()
            if len(y_true) != len(ds):
                raise RuntimeError(f"{display}: predicted {len(y_true)} images but test set has {len(ds)}")

            acc = float(accuracy_score(y_true, y_pred))
            labels_idx = list(range(len(classes)))
            p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
                y_true, y_pred, labels=labels_idx, average="macro", zero_division=0
            )
            p_w, r_w, f1_w, _ = precision_recall_fscore_support(
                y_true, y_pred, labels=labels_idx, average="weighted", zero_division=0
            )
            p_cls, r_cls, f1_cls, support = precision_recall_fscore_support(
                y_true, y_pred, labels=labels_idx, average=None, zero_division=0
            )
            report_dict = classification_report(
                y_true, y_pred, labels=labels_idx, target_names=classes, digits=4, zero_division=0, output_dict=True
            )
            report_text = classification_report(
                y_true, y_pred, labels=labels_idx, target_names=classes, digits=4, zero_division=0
            )
            cm = confusion_matrix(y_true, y_pred, labels=labels_idx)

            # Original console output
            print(f"\n===== {display} on test =====", flush=True)
            print("accuracy:", round(acc, 4), flush=True)
            print(f"precision (macro): {p_macro:.4f}  recall (macro): {r_macro:.4f}  f1 (macro): {f1_macro:.4f}", flush=True)
            print(f"precision (weighted): {p_w:.4f}  recall (weighted): {r_w:.4f}  f1 (weighted): {f1_w:.4f}", flush=True)
            print(report_text, flush=True)
            print("confusion matrix:", flush=True)
            print(cm, flush=True)

            # Original confusion-matrix chart
            disp = ConfusionMatrixDisplay(cm, display_labels=classes)
            disp.plot(cmap="Blues", values_format="d")
            plt.title(f"{display} - test confusion matrix")
            plt.tight_layout()
            conf_path = cfg.OUTPUTS_DIR / f"{short}_confusion.png"
            plt.savefig(conf_path, dpi=130)
            plt.close()

            # Original learning curves
            curves_path = cfg.OUTPUTS_DIR / f"{short}_curves.png"
            if spec["history"].exists():
                plot_curves(short, display, spec["history"], curves_path)
            else:
                print(f"[warn] history not found ({spec['history']}); skipping learning-curve plot", flush=True)

            best_val_acc, best_val_epoch = history_summary(spec["history"])
            duration = time.time() - t0
            durations[key] = duration
            accuracies[key] = acc

            per_class = {
                cls: {
                    "precision": r6(p_cls[i]),
                    "recall": r6(r_cls[i]),
                    "f1_score": r6(f1_cls[i]),
                    "support": int(support[i]),
                }
                for i, cls in enumerate(classes)
            }
            metrics["models"][key] = {
                "display_name": display,
                "checkpoint": str(ckpt),
                "checkpoint_size_bytes": ckpt.stat().st_size,
                "history_path": str(spec["history"]) if spec["history"].exists() else None,
                "best_val_acc": best_val_acc,
                "best_val_acc_epoch": best_val_epoch,
                "eval_batch_size": used_bs,
                "test_images": int(len(y_true)),
                "accuracy": r6(acc),
                "precision_macro": r6(p_macro),
                "recall_macro": r6(r_macro),
                "f1_macro": r6(f1_macro),
                "precision_weighted": r6(p_w),
                "recall_weighted": r6(r_w),
                "f1_weighted": r6(f1_w),
                "per_class": per_class,
                "confusion_matrix": {"labels": classes, "matrix": cm.tolist()},
                "classification_report": report_dict,
                "classification_report_text": report_text,
            }

            report_lines += [
                f"===== {display} on test =====",
                f"checkpoint: {ckpt}",
                f"best validation accuracy (from history): {best_val_acc} (epoch {best_val_epoch})",
                f"eval batch size: {used_bs}   test images: {len(y_true)}   time: {duration:.1f}s",
                f"accuracy: {acc:.4f}",
                f"precision (macro / weighted): {p_macro:.4f} / {p_w:.4f}",
                f"recall    (macro / weighted): {r_macro:.4f} / {r_w:.4f}",
                f"f1-score  (macro / weighted): {f1_macro:.4f} / {f1_w:.4f}",
                report_text.rstrip(),
                f"confusion matrix ({classes}):",
                str(cm),
                "",
            ]
        except Exception as exc:
            if cfg.is_oom_error(exc):
                msg = f"{display}: CUDA out of memory during evaluation even at batch size 1"
            else:
                msg = f"{display}: evaluation failed: {type(exc).__name__}: {exc}"
            print(f"[error] {msg}", flush=True)
            metrics["errors"].append(msg)
            report_lines.append(f"[ERROR] {msg}\n")
            cfg.cuda_cleanup()

    # ---- Comparison chart (original style) ----
    if "cnn" in accuracies and "vgg16" in accuracies:
        acc_cnn, acc_vgg = accuracies["cnn"], accuracies["vgg16"]
        fig = plt.figure(figsize=(5, 4))
        plt.bar(["CNN (from scratch)", "VGG16 (transfer)"], [acc_cnn, acc_vgg], color=["#7aa2f7", "#bb9af7"])
        plt.ylim(0, 1.08)  # headroom so the value labels above the bars are not clipped
        plt.ylabel("test accuracy")
        plt.title("CNN vs VGG16")
        for i, v in enumerate([acc_cnn, acc_vgg]):
            plt.text(i, v + 0.02, str(round(v, 4)), ha="center")
        plt.tight_layout()
        plt.savefig(cfg.OUTPUTS_DIR / "comparison.png", dpi=130)
        plt.close(fig)
        metrics["comparison"] = {
            "cnn_accuracy": r6(acc_cnn),
            "vgg16_accuracy": r6(acc_vgg),
            "accuracy_gap_vgg16_minus_cnn": r6(acc_vgg - acc_cnn),
            "chart": str(cfg.OUTPUTS_DIR / "comparison.png"),
        }
        report_lines += [
            "===== COMPARISON =====",
            f"CNN accuracy: {acc_cnn:.4f} | VGG16 accuracy: {acc_vgg:.4f} | "
            f"gap (VGG16 - CNN): {acc_vgg - acc_cnn:+.4f}",
            f"FINAL: CNN {round(acc_cnn, 4)} | VGG16 {round(acc_vgg, 4)}",
            "",
        ]
        print("", flush=True)
        print("FINAL:", "CNN", round(acc_cnn, 4), "| VGG16", round(acc_vgg, 4), flush=True)
    else:
        missing = [MODEL_SPECS[k]["display"] for k in MODEL_SPECS if k not in accuracies]
        print(f"\n[warn] comparison chart not created; missing results for: {', '.join(missing)}", flush=True)
        report_lines += [f"[WARN] comparison incomplete; missing: {', '.join(missing)}", ""]

    metrics["evaluation_seconds"] = {k: round(v, 2) for k, v in durations.items()}
    cfg.save_json_atomic(cfg.METRICS_PATH, metrics)
    with open(cfg.EVAL_REPORT_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines) + "\n")

    print(f"\nmetrics saved: {cfg.METRICS_PATH}", flush=True)
    print(f"report saved : {cfg.EVAL_REPORT_PATH}", flush=True)
    print(f"plots saved  : {cfg.OUTPUTS_DIR}", flush=True)

    if metrics["errors"]:
        print("[done] evaluation finished with errors; see messages above.", flush=True)
        return 2
    print("[done] evaluation finished successfully.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
