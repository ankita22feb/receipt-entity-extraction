"""Receipt reader: Streamlit demo app.

Run from the project folder (with the venv active):
    streamlit run app.py

Pipeline (src/pipeline.py): deskew -> PaddleOCR -> digit fix -> OCR-trained BiLSTM-CRF (3 seeds) + LR -> 4 fields.
For SROIE test receipts (and Test D photos of them), the official answers are shown next to the extracted fields.
Uploaded photos are processed in memory and never saved.
"""
import html
import json
import os
import re
import sys
from difflib import SequenceMatcher
from pathlib import Path

os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")   # models are already downloaded

import cv2
import numpy as np
import streamlit as st
from rapidfuzz import fuzz

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import pipeline                       # noqa: E402
import receipt_utils as U             # noqa: E402

SAMPLES = ROOT / "app_samples"
FIELD_NAMES = {"COMPANY": "Company", "ADDRESS": "Address", "DATE": "Date", "TOTAL": "Total"}
COLOURS = {"COMPANY": (37, 99, 235), "ADDRESS": (22, 140, 74), "DATE": (202, 110, 4), "TOTAL": (194, 54, 47)}   # RGB
GROUPS = {"new shop": "from a shop the model never saw in training",
          "same shop": "from a shop seen in training (a different receipt)",
          "near-copy": "almost identical to a training receipt"}

st.set_page_config(page_title="Receipt reader", page_icon="🧾", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Instrument+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;700&display=swap');
:root { --paper:#F7F8F5; --ink:#23272D; --faded:#7D848D; --rule:#CFD3CC; --bg:#E9ECE7;
        --exact:#1F7A4D; --close:#9A6A12; --wrong:#B3332C; --mark:#FFE58A; }
.stApp { background: var(--bg); }
html, body, .stApp, .stMarkdown, button, input, label { font-family: 'Instrument Sans', sans-serif; color: var(--ink); }
.block-container { padding-top: 2.2rem; max-width: 1320px; }
[data-testid='stSidebar'] * { font-size: 1.02rem; }
[data-testid='stSidebar'] [data-testid='stCaptionContainer'] * { font-size: .92rem; }
h1.title { font-size: 2.15rem; font-weight: 700; letter-spacing: -0.02em; margin: 0 0 .3rem; }
p.lede { color: var(--faded); font-size: 1.12rem; max-width: 64ch; margin: 0 0 1.6rem; line-height: 1.5; }

.slip { background: var(--paper); font-family: 'JetBrains Mono', monospace; font-size: 1rem; line-height: 1.55;
        padding: 28px 30px 32px; position: relative; margin-bottom: 26px; }
.slip::after { content: ""; position: absolute; left: 0; right: 0; bottom: -9px; height: 9px;
        background: linear-gradient(-45deg, transparent 6px, var(--paper) 0) 0 0 / 12px 9px repeat-x,
                    linear-gradient(45deg, transparent 6px, var(--paper) 0) 0 0 / 12px 9px repeat-x; }
.slip .head { text-align: center; padding-bottom: 12px; border-bottom: 1px dashed var(--rule); margin-bottom: 14px; }
.slip .head .score { font-size: 1.22rem; font-weight: 700; }
.slip .head .meta { color: var(--faded); font-size: .9rem; }
.slip .row { padding: 10px 0 12px; border-bottom: 1px dashed var(--rule); }
.slip .row:last-of-type { border-bottom: none; }
.slip .name { display: flex; align-items: center; gap: 8px; font-weight: 700; font-size: .92rem; color: var(--faded); }
.slip .sw { width: 12px; height: 12px; display: inline-block; }
.slip .value { font-size: 1.12rem; font-weight: 500; margin: 3px 0 0 18px; word-break: break-word; }
.slip .official { margin: 5px 0 0 18px; color: var(--faded); font-size: .98rem; word-break: break-word; }
.slip .official b { font-weight: 500; color: var(--ink); }
.slip .value, .slip .official { position: relative; padding-left: 5.4rem; }
.slip .lbl { position: absolute; left: 0; top: .15em; color: var(--faded); font-weight: 400; font-size: .84rem; }
.slip mark { background: var(--mark); color: var(--ink); padding: 0 1px; }
.slip .tag { margin: 7px 0 0 18px; font-size: .92rem; font-weight: 700; }
.tag.exact { color: var(--exact); } .tag.close { color: var(--close); } .tag.wrong { color: var(--wrong); }
.slip .foot { text-align: center; color: var(--faded); font-size: .86rem; padding-top: 12px; border-top: 1px dashed var(--rule); }

.legend { display: flex; flex-wrap: wrap; gap: 16px; font-size: 1rem; color: var(--faded); margin-top: 6px; }
.legend span { display: inline-flex; align-items: center; gap: 6px; }
.legend i { width: 13px; height: 13px; display: inline-block; }

.facts { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 0; border-top: 1px solid var(--rule);
         margin-top: 4px; }
.facts div { padding: 10px 12px 0 0; }
.facts dt { color: var(--faded); font-size: .92rem; }
.facts dd { margin: 0; font-weight: 600; font-size: 1.2rem; }
.facts small { display: block; color: var(--faded); font-weight: 400; font-size: .86rem; }
@media (max-width: 700px) { .facts { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
</style>
""", unsafe_allow_html=True)


# ---------- loading (once per app session) ----------
@st.cache_resource(show_spinner="Loading the models (first time only, about a minute)…")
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


def gold_for(name):
    answers = official_answers()
    rid = re.search(r"X\d{8,}", name)                 # also finds the receipt id inside Test D file names
    return answers.get(name) or (answers.get(rid.group(0) + ".jpg") if rid else None)


# ---------- display helpers ----------
NUM_DATE = re.compile(r"(?<!\d)(\d{1,2})\s*([/\-.])\s*(\d{1,2})\s*\2\s*(\d{4}|\d{2})")
MONTHS = "JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|SEPT|OCT|NOV|DEC"
WORD_DATE = re.compile(rf"(?<!\d)\d{{1,2}}\s*[-\s]\s*(?:{MONTHS})[A-Z]*\.?\s*[-\s]\s*\d{{2,4}}", re.I)


def tidy(field, value):
    """Text shown in the app. The match check always uses the full extracted value."""
    value = value.strip(" :;,")
    if field == "DATE":
        m = NUM_DATE.search(value)                   # numeric dates first: 20/03/2018, 23-01-2019
        if m:
            d, sep, mo, y = m.groups()
            return f"{d}{sep}{mo}{sep}{y}"
        m = WORD_DATE.search(value)                  # then dates with a month name: 12 JAN 2018
        if m:
            return m.group(0)
    return value


def diff_marks(pred, gold):
    """Both strings as HTML, with the characters that differ highlighted."""
    sm = SequenceMatcher(None, pred, gold, autojunk=False)
    a, b = [], []
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        p, g = html.escape(pred[i1:i2]), html.escape(gold[j1:j2])
        if op == "equal":
            a.append(p); b.append(g)
        else:
            if p: a.append(f"<mark>{p}</mark>")
            if g: b.append(f"<mark>{g}</mark>")
    return "".join(a), "".join(b)


def draw_boxes(img_bgr, field_boxes):
    img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).copy()
    thick = max(2, img.shape[1] // 350)
    for f, boxes in field_boxes.items():
        for x0, y0, x1, y1 in boxes:
            cv2.rectangle(img, (x0 - 2, y0 - 2), (x1 + 2, y1 + 2), COLOURS[f], thick)
    return img


def swatch(f):
    return f"<i class='sw' style='background:rgb{COLOURS[f]}'></i>"


def slip_html(name, out, gold):
    rows, n_exact = [], 0
    for f in pipeline.FIELDS:
        raw = out["fields"][f]
        shown = tidy(f, raw) or "(not found)"
        row = f"<div class='row'><div class='name'>{swatch(f)}{FIELD_NAMES[f]}</div>"
        if gold:
            g = gold["entities"][f]
            exact = U.field_correct(f, raw, g)
            close = U.field_close(f, U.clean_field(f, raw), U.clean_field(f, g))
            n_exact += exact
            if exact:
                row += (f"<div class='value'><span class='lbl'>model</span>{html.escape(shown)}</div>"
                        f"<div class='official'><span class='lbl'>official</span><b>{html.escape(g)}</b></div>"
                        f"<div class='tag exact'>✓ exact match</div>")
            else:
                p, o = diff_marks(shown, g)
                sim = fuzz.ratio(U.clean_field(f, raw), U.clean_field(f, g))
                kind, label = ("close", "≈ close") if close else ("wrong", "✗ different")
                row += (f"<div class='value'><span class='lbl'>model</span>{p}</div>"
                        f"<div class='official'><span class='lbl'>official</span><b>{o}</b></div>"
                        f"<div class='tag {kind}'>{label}: {sim:.0f}% similar</div>")
        else:
            row += f"<div class='value'>{html.escape(shown)}</div>"
        rows.append(row + "</div>")

    if gold:
        group = GROUPS.get(gold.get("group"), "")
        head = (f"<div class='score'>{n_exact} of 4 fields match the official answer exactly</div>"
                f"<div class='meta'>SROIE test receipt {html.escape(Path(name).stem)}{', ' + group if group else ''}</div>")
    else:
        head = (f"<div class='score'>Fields read from your photo</div>"
                f"<div class='meta'>{html.escape(name)}: no official answer to compare with</div>")
    foot = "Highlighted characters differ from the official answer." if gold else "Check the values against your receipt."
    return f"<div class='slip'><div class='head'>{head}</div>{''.join(rows)}<div class='foot'>{foot}</div></div>"


def facts_html(out):
    t = out["seconds"]
    rot = f"{out['angle']:+.1f}°" if abs(out["angle"]) >= 0.5 else "none needed"
    return ("<dl class='facts'>"
            f"<div><dt>Time</dt><dd>{t['total']} s<small>reading the text: {t['ocr']} s</small></dd></div>"
            f"<div><dt>Words read</dt><dd>{out['n_words']}</dd></div>"
            f"<div><dt>Straightened</dt><dd>{rot}</dd></div>"
            f"<div><dt>Sharpness</dt><dd>{out['sharpness']:.0f}<small>blurry below 50</small></dd></div>"
            "</dl>")


# ---------- page ----------
st.markdown("<h1 class='title'>Receipt reader</h1>"
            "<p class='lede'>Reads the company, address, date and total from a receipt photo. "
            "It straightens the photo, reads the text with PaddleOCR, and finds the four fields with a small "
            "BiLSTM-CRF and logistic-regression model trained on Malaysian receipts (SROIE).</p>",
            unsafe_allow_html=True)

with st.sidebar:
    st.subheader("Choose a receipt")
    source = st.radio("Source", ["Sample receipt", "Your own photo"], label_visibility="collapsed")
    image_bytes, name = None, None
    if source == "Sample receipt":
        samples = sorted(SAMPLES.glob("*.jpg")) if SAMPLES.exists() else []
        if samples:
            def label(p):
                g = gold_for(p.name)
                kind = " (tilted)" if "__tilt__" in p.name else " (blurred)" if "__blur__" in p.name else ""
                return f"{(g or {}).get('shop') or p.stem}{kind}"
            pick = st.selectbox("Sample", samples, format_func=label)
            name, image_bytes = pick.name, pick.read_bytes()
        else:
            st.info("Put a few receipt photos in the app_samples folder to see them here.")
    else:
        up = st.file_uploader("Receipt photo, JPG or PNG", type=["jpg", "jpeg", "png"])
        if up is not None:
            name, image_bytes = up.name, up.getvalue()
    run = st.button("Read receipt", type="primary", disabled=image_bytes is None, use_container_width=True)
    st.divider()
    st.caption("Photos are processed in memory and never saved.")
    st.caption("Trained on Malaysian receipts. On receipts from other countries, "
               "the company and address are less reliable.")

if image_bytes is None:
    st.info("Choose a sample receipt or upload a photo in the sidebar.")
    st.stop()

img = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
if img is None:
    st.error("This file could not be opened as an image. Upload a JPG or PNG photo.")
    st.stop()

if run:
    extractor = get_extractor()
    with st.spinner("Reading the receipt. This takes 15 to 30 seconds on a laptop."):
        st.session_state.update(last_name=name, last_out=extractor.extract(img, rid=Path(name).stem))

if st.session_state.get("last_name") != name:          # new photo chosen, not read yet
    left, right = st.columns([1, 1.15], gap="large")
    left.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption=name, use_container_width=True)
    right.markdown("<div class='slip'><div class='head'><div class='score'>Ready to read</div>"
                   "<div class='meta'>Click <b>Read receipt</b> in the sidebar.</div></div>"
                   "<div class='foot'>The four fields will be printed here.</div></div>", unsafe_allow_html=True)
    st.stop()

out, gold = st.session_state["last_out"], gold_for(name)
left, right = st.columns([1, 1.15], gap="large")
with left:
    st.image(draw_boxes(out["image"], out["field_boxes"]), use_container_width=True)
    st.markdown("<div class='legend'>" + "".join(f"<span><i style='background:rgb{COLOURS[f]}'></i>{FIELD_NAMES[f]}</span>"
                                                   for f in pipeline.FIELDS) +
                "<span>boxes = the words used for each field</span></div>", unsafe_allow_html=True)
with right:
    if out["n_words"] == 0:
        st.error("No text was found. Try a sharper photo with the whole receipt in view.")
    if out["blurry"]:
        st.warning("The photo looks blurry. For better results, retake it in good light and hold the camera steady.")
    st.markdown(slip_html(name, out, gold), unsafe_allow_html=True)
    st.markdown(facts_html(out), unsafe_allow_html=True)
    result = {"file": name, **{f.lower(): tidy(f, out["fields"][f]) for f in pipeline.FIELDS}}
    st.download_button("Download the fields (JSON)", json.dumps(result, indent=2),
                       file_name=f"{Path(name).stem}_fields.json", mime="application/json")
    with st.expander("Text read from the photo"):
        st.text("\n".join(out["lines"]) or "(no text found)")
