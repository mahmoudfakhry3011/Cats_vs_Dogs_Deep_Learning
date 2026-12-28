"""End-to-end checks for the FastAPI backend using real image uploads.

Usage:
    python test_api.py                          # tests against http://127.0.0.1:8000
    python test_api.py --require-vgg            # fail if VGG16 is unavailable
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import requests

SAMPLES_DIR = Path(__file__).resolve().parents[1] / "sample_images"
FAILURES = 0


def check(condition: bool, message: str) -> None:
    global FAILURES
    print(f"[{'PASS' if condition else 'FAIL'}] {message}", flush=True)
    if not condition:
        FAILURES += 1


def predict(url: str, model: str | None, filename: str, data: bytes, mime: str = "image/jpeg"):
    form = {"model": model} if model is not None else {}
    return requests.post(f"{url}/predict", files={"file": (filename, data, mime)}, data=form, timeout=180)


def test_valid_image(url: str, model: str, image_path: Path, expected_class: str) -> None:
    data = image_path.read_bytes()
    resp = predict(url, model, image_path.name, data)
    check(resp.status_code == 200, f"{model}: {image_path.name} -> HTTP {resp.status_code}")
    if resp.status_code != 200:
        print("   ", resp.text[:300])
        return
    body = resp.json()
    required = {"model", "display_name", "predicted_class", "confidence", "confidence_percent",
                "probabilities", "device", "filename", "inference_ms"}
    check(required.issubset(body.keys()), f"{model}: response has all required fields {sorted(required)}")
    check(body.get("model") == model, f"{model}: response model key matches ({body.get('model')})")
    probs = body.get("probabilities", {})
    check(set(probs.keys()) == {"Cat", "Dog"}, f"{model}: probabilities keys = {sorted(probs.keys())}")
    check(abs(sum(probs.values()) - 1.0) < 1e-3, f"{model}: probabilities sum to {sum(probs.values()):.6f}")
    best = max(probs, key=probs.get)
    check(body.get("predicted_class") == best, f"{model}: predicted_class matches argmax ({best})")
    check(abs(body.get("confidence", 0) - probs.get(best, 0)) < 1e-4, f"{model}: confidence equals argmax probability")
    check(body.get("filename") == image_path.name, f"{model}: filename echoed back")
    check(
        abs(body.get("confidence_percent", 0) - 100.0 * body.get("confidence", 0)) < 0.05,
        f"{model}: confidence_percent is consistent",
    )
    print(
        f"    -> predicted={body['predicted_class']} (expected {expected_class}), "
        f"confidence={body['confidence_percent']}%, probs={probs}, device={body['device']}, "
        f"{body['inference_ms']} ms",
        flush=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Test the Cats vs Dogs FastAPI backend")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--require-vgg", action="store_true")
    parser.add_argument("--require-cnn", action="store_true")
    args = parser.parse_args()
    url = args.url.rstrip("/")

    print(f"Testing backend at {url}")
    try:
        root = requests.get(f"{url}/", timeout=10)
    except requests.RequestException as exc:
        print(f"[FAIL] backend not reachable: {exc}")
        return 1
    check(root.status_code == 200 and "service" in root.json(), "GET / returns service info")

    health = requests.get(f"{url}/health", timeout=10)
    check(health.status_code == 200, f"GET /health -> HTTP {health.status_code}")
    h = health.json()
    print(f"    health: status={h.get('status')}, device={h.get('device')}, gpu={h.get('gpu')}, "
          f"cuda_available={h.get('cuda_available')}", flush=True)
    models = h.get("models", {})
    cnn_ok = bool(models.get("cnn", {}).get("available"))
    vgg_ok = bool(models.get("vgg16", {}).get("available"))
    for key, info in models.items():
        print(f"    {key}: available={info.get('available')}, device={info.get('device')}, "
              f"classes={info.get('classes')}, test_accuracy={info.get('test_accuracy')}, error={info.get('error')}",
              flush=True)
    if args.require_cnn or args.require_vgg:
        check(cnn_ok, "CNN model is available")
    if args.require_vgg:
        check(vgg_ok, "VGG16 model is available")

    models_resp = requests.get(f"{url}/models", timeout=10)
    check(models_resp.status_code == 200 and "cnn" in models_resp.json(), "GET /models lists cnn")

    cat = SAMPLES_DIR / "sample_cat.jpg"
    dog = SAMPLES_DIR / "sample_dog.jpg"
    check(cat.exists() and dog.exists(), f"sample images exist in {SAMPLES_DIR}")

    if cnn_ok:
        test_valid_image(url, "cnn", cat, "Cat")
        test_valid_image(url, "cnn", dog, "Dog")
        # Default model when the form field is omitted -> cnn
        resp = predict(url, None, cat.name, cat.read_bytes())
        check(resp.status_code == 200 and resp.json().get("model") == "cnn", "missing model field defaults to cnn")
    if vgg_ok:
        test_valid_image(url, "vgg16", cat, "Cat")
        test_valid_image(url, "vgg16", dog, "Dog")
        # 'vgg' alias
        resp = predict(url, "vgg", dog.name, dog.read_bytes())
        check(resp.status_code == 200 and resp.json().get("model") == "vgg16", "model alias 'vgg' maps to vgg16")

    # ---- Error handling ----
    available_model = "cnn" if cnn_ok else ("vgg16" if vgg_ok else "cnn")
    resp = predict(url, available_model, "fake.jpg", b"this is definitely not an image")
    check(resp.status_code == 400, f"corrupted image -> HTTP {resp.status_code} (expected 400): {resp.text[:160]}")

    resp = predict(url, available_model, "notes.txt", b"hello world")
    check(resp.status_code == 400, f"unsupported extension -> HTTP {resp.status_code} (expected 400)")

    resp = predict(url, "resnet50", cat.name, cat.read_bytes())
    check(resp.status_code == 400, f"unknown model -> HTTP {resp.status_code} (expected 400)")

    resp = predict(url, available_model, "empty.jpg", b"")
    check(resp.status_code == 400, f"empty file -> HTTP {resp.status_code} (expected 400)")

    resp = predict(url, available_model, "big.jpg", b"\x00" * (10 * 1024 * 1024 + 1))
    check(resp.status_code == 413, f">10 MB upload -> HTTP {resp.status_code} (expected 413)")

    resp = requests.post(f"{url}/predict", data={"model": available_model}, timeout=30)
    check(resp.status_code == 422, f"missing file field -> HTTP {resp.status_code} (expected 422)")

    if cnn_ok or vgg_ok:
        resp = requests.get(f"{url}/health", timeout=10).json()
        check(resp.get("status") == "ok", f"overall backend status is 'ok' when at least one model is ready ({resp.get('status')})")
        check(
            resp.get("all_models_available") == (cnn_ok and vgg_ok),
            f"all_models_available={resp.get('all_models_available')} matches per-model availability "
            f"(cnn={cnn_ok}, vgg16={vgg_ok})",
        )
        check(
            resp.get("models_loaded") == int(cnn_ok) + int(vgg_ok),
            f"models_loaded={resp.get('models_loaded')} of {resp.get('models_total')}",
        )

    print()
    if FAILURES:
        print(f"RESULT: {FAILURES} check(s) FAILED")
        return 1
    print("RESULT: all API checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
