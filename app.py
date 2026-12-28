"""Receipt Entity Extraction: Streamlit demo app.

Run from the project folder (with the venv active):
    streamlit run app.py

Pipeline (src/pipeline.py): deskew -> PaddleOCR -> digit fix -> OCR-trained BiLSTM-CRF (3 seeds) + LR -> 4 fields.
For SROIE test receipts, the official answers are shown next to the extracted fields.
Uploaded photos are processed in memory and never saved.
"""
import json
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")   # models are already downloaded

import cv2
import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import pipeline                       # noqa: E402
import receipt_utils as U             # noqa: E402

SAMPLES = ROOT / "app_samples"
COLOURS = {"COMPANY": (37, 99, 235), "ADDRESS": (22, 163, 74), "DATE": (217, 119, 6), "TOTAL": (220, 38, 38)}   # RGB

st.set_page_config(page_title="Receipt Entity Extraction", page_icon="🧾", layout="wide")


# ---------- loading (once per app session) ----------
@st.cache_resource(show_spinner="Loading the models (first time only)…")
def get_extractor():
    return pipeline.ReceiptExtractor(ROOT)


@st.cache_data
def official_answers():
    """{image file name: official SROIE answers} for the test receipts (if available)."""
    for path in [ROOT / "data" / "processed" / "sroie_test.json", SAMPLES / "answers.json"]:
        if path.exists():
            recs = json.load(open(path, encoding="utf-8"))
            if isinstance(recs, dict):
                return recs
            return {Path(r["image"]).name: {"entities": r["entities"], "shop": r.get("shop"),
                                            "group": r.get("test_group")} for r in recs}
    return {}


# ---------- display helpers ----------
DATE_RE = re.compile(r"\d{1,2}\s*[/\-.]\s*\d{1,2}\s*[/\-.]\s*\d{2,4}|\d{1,2}\s+[A-Za-z]{3,9}\.?\s+\d{2,4}")


def tidy(field, value):
    """Text to show in the app (the score always uses the full value)."""
    value = value.strip(" :;,")
    if field == "DATE":
        m = DATE_RE.search(value)
        if m:
            d = re.sub(r"\s+", "", m.group(0)) if "/" in m.group(0) or "-" in m.group(0) else m.group(0)
            return d[:10] if re.match(r"\d{1,2}[/\-.]\d{1,2}[/\-.]\d{4}", d) else d
    return value


def draw_boxes(img_bgr, field_boxes):
    img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).copy()
    thick = max(2, img.shape[1] // 400)
    for f, boxes in field_boxes.items():
        for x0, y0, x1, y1 in boxes:
            cv2.rectangle(img, (x0, y0), (x1, y1), COLOURS[f], thick)
    return img


# ---------- page ----------
st.title("🧾 Receipt Entity Extraction")
st.caption("Extracts COMPANY, ADDRESS, DATE and TOTAL from a receipt photo. "
           "Pipeline: deskew → PaddleOCR → digit fix → BiLSTM-CRF + logistic regression (trained on SROIE).")

with st.sidebar:
    st.header("Choose a receipt")
    source = st.radio("Source", ["Sample receipt", "Upload a photo"], label_visibility="collapsed")
    image_bytes, name = None, None
    if source == "Sample receipt":
        samples = sorted(SAMPLES.glob("*.jpg")) if SAMPLES.exists() else []
        if samples:
            answers = official_answers()
            labels = {f"{p.name}  ({answers.get(p.name, {}).get('shop') or 'sample'})": p for p in samples}
            pick = st.selectbox("Sample", list(labels))
            name, image_bytes = labels[pick].name, labels[pick].read_bytes()
        else:
            st.info("No samples found in app_samples/.")
    else:
        up = st.file_uploader("Receipt photo (JPG / PNG)", type=["jpg", "jpeg", "png"])
        if up is not None:
            name, image_bytes = up.name, up.getvalue()
    run = st.button("Extract fields", type="primary", disabled=image_bytes is None, use_container_width=True)
    st.divider()
    st.caption("🔒 Uploaded photos are processed in memory and not stored.")
    st.caption("Trained on Malaysian receipts (SROIE). On receipts from other countries, "
               "COMPANY and ADDRESS are less reliable.")

if image_bytes is None:
    st.info("Pick a sample receipt or upload a photo in the sidebar, then click **Extract fields**.")
    st.stop()

img = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
if img is None:
    st.error("Could not read this image. Please upload a JPG or PNG file.")
    st.stop()

if not run and st.session_state.get("last_name") != name:
    st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption=name, width=420)
    st.stop()

if run:
    extractor = get_extractor()
    with st.spinner("Reading the receipt… (OCR takes 15–30 seconds on a laptop CPU)"):
        out = extractor.extract(img, rid=Path(name).stem)
    st.session_state.update(last_name=name, last_out=out)
out = st.session_state["last_out"]

left, right = st.columns([1, 1.25], gap="large")
with left:
    st.image(draw_boxes(out["image"], out["field_boxes"]), caption=f"{name} (coloured boxes = words used for each field)",
             use_container_width=True)
    st.markdown(" ".join(f"<span style='color:rgb{COLOURS[f]};font-weight:600'>■ {f}</span>" for f in pipeline.FIELDS),
                unsafe_allow_html=True)

with right:
    if out["blurry"]:
        st.warning(f"⚠️ This photo looks blurry (sharpness {out['sharpness']}). "
                   "For better results, retake it in good light and hold the camera steady.")
    if abs(out["angle"]) >= 0.5:
        st.info(f"↻ The photo was straightened by {out['angle']:+.1f}°.")
    if out["n_words"] == 0:
        st.error("No text was found in this photo.")

    gold = official_answers().get(name)
    rows = []
    for f in pipeline.FIELDS:
        pred = out["fields"][f]
        row = {"Field": f, "Extracted": tidy(f, pred) or "—"}
        if gold:
            g = gold["entities"][f]
            exact = U.field_correct(f, pred, g)
            close = U.field_close(f, U.clean_field(f, pred), U.clean_field(f, g))
            row["Official answer"] = g
            row["Match"] = "✅ exact" if exact else ("🟡 close" if close else "❌ wrong")
        rows.append(row)

    st.subheader("Extracted fields")
    if gold:
        n_ok = sum(r["Match"].startswith("✅") for r in rows)
        group = {"new shop": "a shop the model never saw in training",
                 "same shop": "a shop seen in training (different receipt)",
                 "near-copy": "almost identical to a training receipt"}.get(gold.get("group"), "")
        st.caption(f"SROIE test receipt: official answers available. {group}")
        st.metric("Fields exactly right", f"{n_ok} / 4")
    st.dataframe(rows, hide_index=True, use_container_width=True)

    c1, c2, c3 = st.columns(3)
    c1.metric("Time", f"{out['seconds']['total']} s")
    c2.metric("Words read", out["n_words"])
    c3.metric("Sharpness", f"{out['sharpness']:.0f}")

    result = {"file": name, **{f.lower(): tidy(f, out["fields"][f]) for f in pipeline.FIELDS}}
    st.download_button("⬇️ Download result (JSON)", json.dumps(result, indent=2),
                       file_name=f"{Path(name).stem}_fields.json", mime="application/json")
    with st.expander("Show the OCR text"):
        st.text("\n".join(out["lines"]) or "(no text)")
