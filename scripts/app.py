"""Streamlit frontend for the Cats vs Dogs graduation project.

Start the FastAPI backend first (scripts/main.py), then run:
    D:\\Cats_vs_Dogs_storage\\.venv\\Scripts\\python.exe -m streamlit run scripts\\app.py

The backend URL can be overridden with the CATS_DOGS_API_URL environment variable.
"""
from __future__ import annotations

import hashlib
import html
import io
import os
from typing import Optional

import requests
import streamlit as st
from PIL import Image

API_URL = os.environ.get("CATS_DOGS_API_URL", "http://127.0.0.1:8000").rstrip("/")
MAX_UPLOAD_MB = 10
ALLOWED_TYPES = ["jpg", "jpeg", "png", "bmp", "webp"]

MODEL_OPTIONS = {
    "CNN (from scratch)": {
        "key": "cnn",
        "input": "128 × 128 px",
        "arch": "3 conv blocks · 32 / 64 / 128 filters · dense 256 · dropout 0.5",
        "training": "Trained from scratch · 10 epochs · batch 32",
        "emoji": "🧠",
    },
    "VGG16 (transfer learning)": {
        "key": "vgg16",
        "input": "224 × 224 px",
        "arch": "Frozen ImageNet VGG16 features · dense 256 · dropout 0.5",
        "training": "Feature extraction · 5 epochs · batch 4",
        "emoji": "🚀",
    },
}
CLASS_EMOJI = {"Cat": "🐱", "Dog": "🐶"}

CUSTOM_CSS = """
<style>
:root { --ink:#0f172a; --muted:#64748b; --line:#e2e8f0; --brand:#4f46e5; }
.stApp { background: radial-gradient(900px 480px at 8% -10%, #e0e7ff 0%, rgba(224,231,255,0) 60%), radial-gradient(900px 480px at 100% 0%, #fce7f3 0%, rgba(252,231,243,0) 55%), #f8fafc; }
.block-container { max-width: 1180px; padding-top: 1.8rem; padding-bottom: 3rem; }
[data-testid="stSidebar"] { background: #ffffff; border-right: 1px solid var(--line); }
[data-testid="stSidebar"] .block-container { padding-top: 1.4rem; }
.hero { background: linear-gradient(120deg, #1e1b4b 0%, #4338ca 55%, #7c3aed 100%); border-radius: 24px; padding: 2.1rem 2.4rem 2.0rem; color: #ffffff; box-shadow: 0 18px 40px rgba(67, 56, 202, .25); margin-bottom: 1.6rem; }
.hero-badge { display: inline-block; background: rgba(255,255,255,.16); border: 1px solid rgba(255,255,255,.28); border-radius: 999px; padding: .28rem .85rem; font-size: .78rem; letter-spacing: .06em; text-transform: uppercase; margin-bottom: .9rem; }
.hero h1 { color: #ffffff; font-size: 2.7rem; font-weight: 800; letter-spacing: -.02em; margin: 0 0 .45rem 0; padding: 0; line-height: 1.1; }
.hero h1 span { color: #c7d2fe; font-weight: 500; }
.hero p { color: #e0e7ff; font-size: 1.02rem; margin: 0; max-width: 720px; line-height: 1.55; }
.section-title { display: flex; align-items: center; gap: .6rem; font-size: 1.12rem; font-weight: 700; color: var(--ink); margin: .2rem 0 .15rem 0; }
.section-title .step { display: inline-flex; align-items: center; justify-content: center; width: 1.65rem; height: 1.65rem; border-radius: 50%; background: var(--brand); color: #fff; font-size: .85rem; font-weight: 700; }
.section-sub { color: var(--muted); font-size: .88rem; margin: 0 0 .9rem .05rem; }
.placeholder, .waiting { background: #ffffff; border: 1.5px dashed #cbd5e1; border-radius: 18px; padding: 2.3rem 1.4rem; text-align: center; color: #64748b; font-size: .96rem; line-height: 1.6; }
.waiting { border-style: solid; border-color: var(--line); }
.result-card { background: #ffffff; border: 1px solid var(--line); border-radius: 22px; padding: 1.7rem 1.7rem 1.4rem; box-shadow: 0 14px 36px rgba(15, 23, 42, .08); text-align: center; }
.result-emoji { font-size: 3.2rem; line-height: 1; margin-bottom: .35rem; }
.result-label { color: var(--muted); font-size: .78rem; letter-spacing: .12em; text-transform: uppercase; font-weight: 600; }
.result-class { font-size: 2.5rem; font-weight: 800; color: var(--ink); letter-spacing: -.02em; line-height: 1.15; }
.result-conf { display: inline-block; margin-top: .35rem; background: #eef2ff; color: #4338ca; border-radius: 999px; padding: .28rem .95rem; font-weight: 700; font-size: .95rem; }
.result-bars { margin-top: 1.3rem; text-align: left; }
.prob-row { margin-bottom: .7rem; }
.prob-head { display: flex; justify-content: space-between; font-size: .9rem; color: #334155; margin-bottom: .25rem; }
.prob-track { height: 10px; background: #e2e8f0; border-radius: 999px; overflow: hidden; }
.prob-fill { height: 100%; border-radius: 999px; }
.low-conf { margin-top: .8rem; background: #fffbeb; border: 1px solid #fde68a; color: #92400e; border-radius: 12px; padding: .55rem .8rem; font-size: .86rem; }
.result-foot { margin-top: 1.1rem; padding-top: .85rem; border-top: 1px solid var(--line); color: var(--muted); font-size: .82rem; }
.side-brand { font-size: 1.35rem; font-weight: 800; color: var(--ink); letter-spacing: -.01em; }
.side-sub { color: var(--muted); font-size: .82rem; margin-top: -.25rem; margin-bottom: .9rem; }
.status-row { display: flex; align-items: center; gap: .5rem; font-size: .92rem; color: var(--ink); }
.dot { width: .62rem; height: .62rem; border-radius: 50%; display: inline-block; }
.meta-line { color: var(--muted); font-size: .8rem; margin: .25rem 0 .55rem 1.1rem; }
.model-line { font-size: .85rem; color: #334155; margin: .28rem 0; line-height: 1.4; }
.error-line { font-size: .8rem; color: #b91c1c; background: #fef2f2; border: 1px solid #fecaca; border-radius: 10px; padding: .45rem .6rem; margin: .35rem 0; word-break: break-word; }
.note-line { font-size: .78rem; color: #92400e; background: #fffbeb; border: 1px solid #fde68a; border-radius: 10px; padding: .4rem .6rem; margin: .3rem 0 .45rem 0; word-break: break-word; }
.hint-box { font-size: .78rem; color: #475569; background: #f1f5f9; border-radius: 10px; padding: .55rem .65rem; margin-top: .5rem; line-height: 1.55; }
.hint-box code { font-size: .74rem; white-space: normal; word-break: break-all; }
.side-card { background: #f8fafc; border: 1px solid var(--line); border-radius: 16px; padding: .95rem 1rem; margin-top: .7rem; }
.side-card-title { font-weight: 700; color: var(--ink); font-size: .95rem; margin-bottom: .55rem; }
.kv { display: flex; flex-direction: column; margin-bottom: .5rem; }
.kv span { color: var(--muted); font-size: .72rem; text-transform: uppercase; letter-spacing: .08em; font-weight: 600; }
.kv b { color: #334155; font-size: .84rem; font-weight: 600; line-height: 1.45; }
.side-foot { color: var(--muted); font-size: .76rem; line-height: 1.6; margin-top: 1rem; }
</style>
"""


def esc(value) -> str:
    return html.escape(str(value), quote=True)


def render_html(markup: str) -> None:
    """Render an HTML block without markdown indentation surprises."""
    compact = "".join(line.strip() for line in markup.strip().splitlines())
    st.markdown(compact, unsafe_allow_html=True)


@st.cache_data(ttl=5, show_spinner=False)
def fetch_health(api_url: str):
    try:
        resp = requests.get(f"{api_url}/health", timeout=4)
        resp.raise_for_status()
        return resp.json(), None
    except requests.RequestException as exc:
        return None, str(exc)
    except ValueError as exc:
        return None, f"Invalid response from backend: {exc}"


def call_predict(api_url: str, filename: str, data: bytes, mime: str, model_key: str):
    try:
        resp = requests.post(
            f"{api_url}/predict",
            files={"file": (filename, data, mime)},
            data={"model": model_key},
            timeout=120,
        )
    except requests.ConnectionError:
        return None, (
            f"Cannot reach the backend at {api_url}. Make sure the FastAPI server is running "
            f"(python scripts/main.py), then refresh the backend status."
        )
    except requests.Timeout:
        return None, "The backend took too long to respond. Please try again."
    except requests.RequestException as exc:
        return None, f"Request failed: {exc}"

    if resp.status_code != 200:
        try:
            detail = resp.json().get("detail", resp.text)
        except ValueError:
            detail = resp.text
        if isinstance(detail, list):
            detail = "; ".join(str(item.get("msg", item)) if isinstance(item, dict) else str(item) for item in detail)
        return None, f"Backend error ({resp.status_code}): {detail}"
    try:
        return resp.json(), None
    except ValueError:
        return None, "The backend returned an unreadable response."


def render_prediction(result: dict) -> None:
    predicted = str(result.get("predicted_class", "?"))
    conf_pct = float(result.get("confidence_percent", 0.0))
    probs = result.get("probabilities", {}) or {}
    emoji = CLASS_EMOJI.get(predicted, "🐾")

    bars = ""
    for class_name, prob in sorted(probs.items(), key=lambda kv: kv[1], reverse=True):
        pct = max(0.0, min(100.0, float(prob) * 100.0))
        fill = "#6366f1" if class_name == predicted else "#cbd5e1"
        bars += (
            f'<div class="prob-row"><div class="prob-head"><span>{esc(class_name)}</span>'
            f'<b>{pct:.2f}%</b></div><div class="prob-track">'
            f'<div class="prob-fill" style="width:{pct:.2f}%;background:{fill}"></div></div></div>'
        )
    low_conf = ""
    if conf_pct < 60.0:
        low_conf = '<div class="low-conf">⚠️ Low confidence — the model is uncertain about this image.</div>'

    ms = result.get("inference_ms")
    timing = f" · {float(ms):.1f} ms" if isinstance(ms, (int, float)) else ""
    foot = (
        f"Model: {esc(result.get('display_name', result.get('model', '')))} · "
        f"Device: {esc(result.get('device', ''))}{timing}"
    )
    render_html(
        f'<div class="result-card"><div class="result-emoji">{emoji}</div>'
        f'<div class="result-label">Predicted class</div>'
        f'<div class="result-class">{esc(predicted)}</div>'
        f'<div class="result-conf">{conf_pct:.2f}% confidence</div>'
        f'<div class="result-bars">{bars}</div>{low_conf}'
        f'<div class="result-foot">{foot}</div></div>'
    )


def main() -> None:
    st.set_page_config(
        page_title="Cats vs Dogs · Deep Learning Classifier",
        page_icon="🐾",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    health, health_err = fetch_health(API_URL)

    # Sidebar first so the selected model is known for the whole page.
    with st.sidebar:
        render_html('<div class="side-brand">🐾 Cats vs Dogs</div>')
        render_html('<div class="side-sub">Graduation project · model playground</div>')
        if health:
            status = str(health.get("status", "unknown"))
            color = "#10b981" if status == "ok" else "#ef4444"
            label = "Backend online" if status == "ok" else "Backend unavailable"
            render_html(
                f'<div class="status-row"><span class="dot" style="background:{color}"></span><b>{label}</b></div>'
            )
            device_text = str(health.get("device", "?"))
            if health.get("cuda_available") and health.get("gpu"):
                device_text += f" · {health['gpu']}"
            loaded = health.get("models_loaded")
            total = health.get("models_total")
            if health.get("all_models_available") is False and loaded is not None and total is not None:
                device_text += f" · {loaded}/{total} models ready"
            render_html(f'<div class="meta-line">Device: {esc(device_text)}</div>')
            for key, info in health.get("models", {}).items():
                available = bool(info.get("available"))
                icon = "✅" if available else "⏳"
                text = esc(info.get("display_name", key))
                acc = info.get("test_accuracy")
                if available and isinstance(acc, (int, float)):
                    text += f" — test acc {acc * 100:.2f}%"
                elif not available:
                    text += " — not available yet"
                render_html(f'<div class="model-line">{icon} {text}</div>')
                if not available and info.get("error"):
                    render_html(f'<div class="note-line">{esc(info["error"])}</div>')
        else:
            render_html(
                '<div class="status-row"><span class="dot" style="background:#ef4444"></span><b>Backend offline</b></div>'
            )
            render_html(f'<div class="error-line">Could not reach {esc(API_URL)}<br>{esc(health_err or "")}</div>')
            render_html(
                '<div class="hint-box">Start the FastAPI backend:<br>'
                '<code>.\\.venv\\Scripts\\python.exe scripts\\main.py</code></div>'
            )
        if st.button("Refresh backend status", width="stretch"):
            fetch_health.clear()
            st.rerun()

        st.markdown("##### Choose a model")
        selected_label = st.radio(
            "Model",
            list(MODEL_OPTIONS.keys()),
            index=0,
            label_visibility="collapsed",
            key="model_choice",
        )
        spec = MODEL_OPTIONS[selected_label]
        render_html(
            f'<div class="side-card"><div class="side-card-title">{spec["emoji"]} {esc(selected_label)}</div>'
            f'<div class="kv"><span>Input</span><b>{esc(spec["input"])}</b></div>'
            f'<div class="kv"><span>Architecture</span><b>{esc(spec["arch"])}</b></div>'
            f'<div class="kv"><span>Training</span><b>{esc(spec["training"])}</b></div></div>'
        )
        render_html(
            '<div class="side-foot">Dataset: Kaggle Cats vs Dogs · 24,998 images · 70 / 15 / 15 split<br>'
            'Test accuracy is measured on the independent test set.</div>'
        )
    model_key = spec["key"]

    # ---------------- Hero ----------------
    render_html(
        '<div class="hero"><div class="hero-badge">🎓 Graduation Project · Deep Learning</div>'
        '<h1>Cats <span>vs</span> Dogs</h1>'
        '<p>Upload a photo and compare two computer-vision approaches: a convolutional neural network '
        'trained from scratch and a pretrained VGG16 feature extractor.</p></div>'
    )

    left, right = st.columns([1.05, 1.0], gap="large")

    uploaded = None
    image: Optional[Image.Image] = None
    image_id: Optional[str] = None
    file_bytes = b""

    with left:
        render_html('<div class="section-title"><span class="step">1</span> Upload an image</div>')
        render_html('<div class="section-sub">JPG, PNG, BMP or WEBP · up to 10 MB</div>')
        uploaded = st.file_uploader(
            "Upload a cat or dog photo",
            type=ALLOWED_TYPES,
            label_visibility="collapsed",
            help="Pick a clear photo of a cat or a dog.",
        )
        if uploaded is not None:
            file_bytes = uploaded.getvalue()
            if len(file_bytes) == 0:
                st.error("This file is empty. Please choose another image.")
            elif len(file_bytes) > MAX_UPLOAD_MB * 1024 * 1024:
                st.error(
                    f"This file is {len(file_bytes) / 1e6:.1f} MB. Please upload an image up to {MAX_UPLOAD_MB} MB."
                )
            else:
                try:
                    with Image.open(io.BytesIO(file_bytes)) as probe:
                        probe.load()
                        image = probe.convert("RGB")
                except Exception as exc:
                    st.error(
                        f"Could not read this image ({type(exc).__name__}: {exc}). "
                        "Please choose a valid JPG, PNG, BMP or WEBP file."
                    )

            if image is not None:
                st.image(
                    image,
                    caption=f"{uploaded.name} · {image.size[0]}×{image.size[1]} px · {len(file_bytes) / 1024:.0f} KB",
                    width="stretch",
                )
                digest = hashlib.sha1(file_bytes).hexdigest()[:12]
                image_id = f"{uploaded.name}:{len(file_bytes)}:{digest}"
                if st.button(f"Classify with {selected_label}", type="primary", width="stretch"):
                    with st.spinner(f"Running {selected_label} inference…"):
                        result, error = call_predict(
                            API_URL,
                            uploaded.name,
                            file_bytes,
                            uploaded.type or "application/octet-stream",
                            model_key,
                        )
                    if error:
                        st.session_state.pop("prediction", None)
                        st.session_state["prediction_error"] = {
                            "message": error,
                            "image_id": image_id,
                            "model_key": model_key,
                        }
                    else:
                        st.session_state["prediction"] = {
                            "result": result,
                            "image_id": image_id,
                            "model_key": model_key,
                        }
                        st.session_state.pop("prediction_error", None)
        else:
            render_html('<div class="placeholder">📤 Drop a photo here or browse your files to get started.</div>')

    with right:
        render_html('<div class="section-title"><span class="step">2</span> Prediction</div>')
        render_html('<div class="section-sub">Live result from the FastAPI backend</div>')
        prediction = st.session_state.get("prediction")
        pred_error = st.session_state.get("prediction_error")
        if uploaded is None or image is None:
            render_html(
                '<div class="waiting">The prediction will appear here.<br>'
                'Upload an image, choose a model in the sidebar and press <b>Classify</b>.</div>'
            )
        elif isinstance(pred_error, dict) and pred_error.get("image_id") == image_id and pred_error.get("model_key") == model_key:
            st.error(pred_error.get("message", "Prediction failed."))
        elif prediction and prediction.get("image_id") == image_id and prediction.get("model_key") == model_key:
            render_prediction(prediction["result"])
        else:
            render_html(
                f'<div class="waiting">Image ready.<br>Press <b>Classify with {esc(selected_label)}</b> to see the prediction.</div>'
            )


if __name__ == "__main__":
    main()
