"""Shared code for all model notebooks (03-07): features, post-processing v3 and scoring.

Everything here was designed and frozen in notebook 03. Do not change the rules,
so that every model is post-processed and scored in exactly the same way.
"""
import re
import numpy as np
import pandas as pd
from rapidfuzz import fuzz

ENT = ["COMPANY", "ADDRESS", "DATE", "TOTAL"]
LABELS5 = ["O"] + ENT                                   # word-level classes

# ---------------------------------------------------------------- word features
def norm(s):
    return re.sub(r"\s+", " ", str(s).upper()).strip()

DATE_RE   = re.compile(r"\d{1,4}[/\-.]\d{1,2}[/\-.]\d{2,4}|\d{1,2}(JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)", re.I)
AMOUNT_RE = re.compile(r"^(RM)?\d{1,7}(,\d{3})*\.\d{2}$", re.I)
TIME_RE   = re.compile(r"\d{1,2}:\d{2}")
ROW_KEYS = {
    "row_total":    r"(?<!SUB)(?<!SUB )(?<!SUB-)TOTAL",
    "row_final":    r"ROUND|GRAND|\bNETT?\b|AM(OU)?N?T\.?\s?DUE|PAYABLE",
    "row_subtotal": r"SUB\s?-?\s?TOTAL",
    "row_cash":     r"\bCASH\b|\bCHANGE\b|TENDER|\bPAID\b|BALANCE|\bCARD\b",
    "row_tax":      r"\bGST\b|\bTAX\b|\bSST\b",
    "row_date":     r"DATE|TARIKH|\bDT\b",
    "row_tel":      r"\bTEL\b|\bFAX\b|PHONE",
}
PATTERN = ["is_date", "is_amount", "is_time", "digit_ratio", "is_upper", "length", "is_max_amount"]
ROWF = list(ROW_KEYS)
POS = ["x0", "y0", "x1", "y1", "width", "height", "x_center", "row_rank"]

def to_amount(s):
    s = str(s).upper().replace("RM", "").replace(",", "")
    m = re.search(r"\d+\.\d{2}", s)
    return float(m.group()) if m else None

def word_table(recs):
    """One row per word: label + text columns + numeric features (notebook 03, Cell 2)."""
    rows = []
    for r in recs:
        n_rows = max(r["row_ids"]) + 1
        row_text = {}
        for w, rid in zip(r["words"], r["row_ids"]):
            row_text[rid] = row_text.get(rid, "") + " " + w
        row_flags = {rid: {k: int(bool(re.search(p, norm(t)))) for k, p in ROW_KEYS.items()}
                     for rid, t in row_text.items()}
        amounts = [to_amount(w) for w in r["words"] if AMOUNT_RE.match(norm(w))]
        max_amount = max(amounts) if amounts else None
        words = r["words"]
        for k, (w, b, rid, shape, tag) in enumerate(zip(words, r["boxes"], r["row_ids"], r["shapes"], r["tags"])):
            is_amt = bool(AMOUNT_RE.match(norm(w)))
            rows.append({
                "rid": r["id"], "test_group": r.get("test_group"), "sample_weight": r.get("sample_weight", 1.0),
                "label": tag[2:] if tag != "O" else "O", "tag": tag,
                "word": w, "shape": shape, "row_text": row_text[rid].strip(),
                "prev_word": words[k - 1] if k > 0 else "<START>",
                "next_word": words[k + 1] if k + 1 < len(words) else "<END>",
                "is_date": int(bool(DATE_RE.search(w))), "is_amount": int(is_amt), "is_time": int(bool(TIME_RE.search(w))),
                "digit_ratio": sum(c.isdigit() for c in w) / max(len(w), 1),
                "is_upper": int(w.isupper()), "length": min(len(w), 30) / 30,
                "is_max_amount": int(is_amt and max_amount is not None and to_amount(w) == max_amount),
                **row_flags[rid],
                "x0": b[0] / 1000, "y0": b[1] / 1000, "x1": b[2] / 1000, "y1": b[3] / 1000,
                "width": (b[2] - b[0]) / 1000, "height": (b[3] - b[1]) / 1000,
                "x_center": (b[0] + b[2]) / 2000, "row_rank": rid / max(n_rows - 1, 1),
            })
    return pd.DataFrame(rows)

SUFFIX_RE   = re.compile(r"\bSDN\b|\bBHD\b|\bS/B\b|ENTERPRISE|TRADING|RESTORAN|HARDWARE|\bCOMPANY\b|\bCO\b")
ADDR_RE     = re.compile(r"\bJALAN\b|\bJLN\b|\bTAMAN\b|\bTMN\b|\bLOT\b|\bBANDAR\b|\bLORONG\b|\bKUALA\b|\bSELANGOR\b|\bJOHOR\b|\bJAYA\b")
POSTCODE_RE = re.compile(r"\b\d{5}\b")
ANTI_RE     = re.compile(r"\bGST\b|TOTAL|\bRM\b|\bTAX\b|INVOICE|\bTEL\b|\bFAX\b|RECEIPT|CASHIER")
LINE = ["line_rank", "line_top3", "line_centered", "line_width", "line_height", "line_nwords", "line_digits",
        "line_suffix", "line_address", "line_postcode", "line_anti",
        "above_suffix", "above_address", "below_suffix", "below_address"]

def line_features(recs):
    """Clues about each word's whole line and its neighbouring lines (notebook 03, Cell 7)."""
    rows = []
    for r in recs:
        b, lids = np.array(r["boxes"], float), r["line_ids"]
        left, right = b[:, 0].min(), b[:, 2].max()
        width, mid = max(right - left, 1), (left + right) / 2
        groups = {}
        for i, l in enumerate(lids):
            groups.setdefault(l, []).append(i)
        info = {}
        for l, idx in groups.items():
            text = norm(" ".join(r["words"][i] for i in idx))
            chars = text.replace(" ", "")
            x0, y0, x1, y1 = b[idx, 0].min(), b[idx, 1].min(), b[idx, 2].max(), b[idx, 3].max()
            info[l] = {"y": (y0 + y1) / 2, "h": y1 - y0,
                       "line_centered": int(abs((x0 + x1) / 2 - mid) < 0.1 * width),
                       "line_width": (x1 - x0) / width,
                       "line_nwords": min(len(idx), 15) / 15,
                       "line_digits": sum(c.isdigit() for c in chars) / max(len(chars), 1),
                       "line_suffix": int(bool(SUFFIX_RE.search(text))),
                       "line_address": int(bool(ADDR_RE.search(text))),
                       "line_postcode": int(bool(POSTCODE_RE.search(text))),
                       "line_anti": int(bool(ANTI_RE.search(text)))}
        order = sorted(info, key=lambda l: info[l]["y"])
        n, med_h = len(order), np.median([info[l]["h"] for l in order]) or 1
        for k, l in enumerate(order):
            above = info[order[k - 1]] if k > 0 else None
            below = info[order[k + 1]] if k + 1 < n else None
            info[l].update({
                "line_rank": k / max(n - 1, 1), "line_top3": int(k < 3),
                "line_height": min(info[l]["h"] / med_h, 3) / 3,
                "above_suffix": above["line_suffix"] if above else 0,
                "above_address": max(above["line_address"], above["line_postcode"]) if above else 0,
                "below_suffix": below["line_suffix"] if below else 0,
                "below_address": max(below["line_address"], below["line_postcode"]) if below else 0})
        rows += [{c: info[l][c] for c in LINE} for l in lids]
    return pd.DataFrame(rows)

def full_table(recs):
    """word_table + line_features, one row per word."""
    return pd.concat([word_table(recs), line_features(recs)], axis=1)

NUMERIC = PATTERN + ROWF + POS + LINE                   # 37 numeric features per word

# ---------------------------------------------------------------- post-processing v3 (frozen)
GAP = {"COMPANY": 2, "ADDRESS": 2, "DATE": 0, "TOTAL": 0}
STOP_ADDR_RE = re.compile(r"\b(TEL|FAX|PHONE|H/P|GST|EMAIL|E-MAIL|WWW|HTTP|SERVED BY|OUTLET|CASHIER)\b")
REG_ANY_RE   = re.compile(r"\(\s*\d{4,8}\s*-?\s*[A-Z]\s*\)|\b\d{5,8}\s?-\s?[A-Z]\b")

def best_block(p, ent):
    cand = list(np.where(p >= 0.5)[0]) or [int(p.argmax())]
    blocks, cur = [], [cand[0]]
    for i in cand[1:]:
        if i - cur[-1] <= GAP[ent] + 1:
            cur.append(i)
        else:
            blocks.append(cur); cur = [i]
    blocks.append(cur)
    score = (lambda b: p[b[0]:b[-1] + 1].sum()) if GAP[ent] else (lambda b: p[b].max())
    best = max(blocks, key=score)
    return list(range(best[0], best[-1] + 1))

def snap_to_rows(idx, ent, row_ids, word_pred, p):
    order = list(dict.fromkeys(row_ids))
    pos = {rw: k for k, rw in enumerate(order)}
    words_of = {}
    for j, rw in enumerate(row_ids):
        words_of.setdefault(rw, []).append(j)
    hit = sorted({row_ids[i] for i in idx}, key=pos.get)
    kept = [rw for rw in hit if 2 * sum(word_pred[j] == ent for j in words_of[rw]) >= len(words_of[rw])]
    if not kept:
        return idx
    if ent == "ADDRESS":
        kept = order[pos[kept[0]]: pos[kept[-1]] + 1]
    else:
        runs, cur = [], [kept[0]]
        for rw in kept[1:]:
            if pos[rw] == pos[cur[-1]] + 1:
                cur.append(rw)
            else:
                runs.append(cur); cur = [rw]
        runs.append(cur)
        kept = max(runs, key=lambda run: sum(p[j] for rw in run for j in words_of[rw]))
    return sorted(j for rw in kept for j in words_of[rw])

def extract_fields_v3(r, P, classes):
    """P: (n_words, n_classes) word probabilities; classes: label name of each column."""
    classes = list(classes)
    word_pred = [classes[k] for k in P.argmax(axis=1)]
    out = {}
    for ent in ENT:
        p = P[:, classes.index(ent)]
        idx = best_block(p, ent)
        if ent in ("COMPANY", "ADDRESS"):
            idx = snap_to_rows(idx, ent, r["row_ids"], word_pred, p)
        text = " ".join(r["words"][i] for i in idx)
        stop = {"COMPANY": REG_ANY_RE, "ADDRESS": STOP_ADDR_RE}.get(ent)
        m = stop.search(text.upper()) if stop else None
        if m and m.start() > 0:
            text = text[:m.start()]
        out[ent] = text.strip()
    return out

# ---------------------------------------------------------------- scoring (fixed version, notebook 03 Cell 14)
MONTHS = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]
REGNO_RE = re.compile(r"\s*\(\s*\d{3,8}\s*-?\s*[A-Z]\s*\)\s*[,.]?\s*$")

def squash(s):
    return re.sub(r"\s+", "", str(s).upper())

def amount_value(s):
    s = str(s).upper().replace("RM", "").replace(",", "")
    m = re.search(r"\d+(?:\.\d{1,2})?", s)
    return round(float(m.group()), 2) if m else None

def date_key(s):
    s = str(s).upper()
    m = re.search(r"(\d{1,4})[/\-.](\d{1,2})[/\-.](\d{2,4})", s)
    if m:
        a, b, c = m.groups()
        if len(a) == 4:
            a, c = c, a
        return (int(a), int(b), c[-2:])
    m = re.search(r"(\d{1,2})\s*(" + "|".join(MONTHS) + r")[A-Z]*\.?\s*(\d{2,4})", s)
    if m:
        return (int(m.group(1)), MONTHS.index(m.group(2)) + 1, m.group(3)[-2:])
    d = re.sub(r"\D", "", s)
    if re.fullmatch(r"(19|20)\d{6}", d):
        return (int(d[6:]), int(d[4:6]), d[2:4])
    return d or None

def field_correct(ent, pred, gold):
    if ent == "TOTAL":
        a, b = amount_value(pred), amount_value(gold)
        return a is not None and a == b
    if ent == "DATE":
        k = date_key(gold)
        return k is not None and date_key(pred) == k
    return squash(pred) == squash(gold)

def clean_field(ent, s):
    if ent == "COMPANY":
        s = REGNO_RE.sub("", s)
    return re.sub(r"[\s,;:]+$", "", s)

def field_close(ent, pred, gold):
    if ent in ("DATE", "TOTAL"):
        return field_correct(ent, pred, gold)
    return fuzz.ratio(squash(pred), squash(gold)) >= 90

def score_predictions(recs, preds):
    """recs: list of receipts; preds: {receipt id: {field: text}} -> one row per field."""
    rows = []
    for r in recs:
        gold = {k.upper(): v for k, v in r["entities"].items()}
        for ent in ENT:
            g = str(gold.get(ent, ""))
            if not g.strip():
                continue
            p, gc = clean_field(ent, preds[r["id"]][ent]), clean_field(ent, g)
            rows.append({"rid": r["id"], "test_group": r.get("test_group"), "field": ent,
                         "pred_clean": p, "gold": g,
                         "exact": field_correct(ent, p, gc), "close": field_close(ent, p, gc)})
    return pd.DataFrame(rows)

def summary_table(res):
    """Exact and close accuracy per field + all fields + all 4 correct (%)."""
    out = res.groupby("field")[["exact", "close"]].mean().reindex(ENT) * 100
    out.loc["ALL FIELDS"] = res[["exact", "close"]].mean().values * 100
    out.loc["ALL 4 CORRECT"] = [res.groupby("rid")[c].all().mean() * 100 for c in ["exact", "close"]]
    return out.round(1)

def group_table(res):
    """Test results by group: every field + all fields + all 4 correct (exact, %)."""
    t = res.pivot_table(index="field", columns="test_group", values="exact", aggfunc="mean").reindex(ENT) * 100
    t.loc["ALL FIELDS"] = res.groupby("test_group").exact.mean() * 100
    t.loc["ALL 4 CORRECT"] = res.groupby(["test_group", "rid"]).exact.all().groupby("test_group").mean() * 100
    return t.round(1)