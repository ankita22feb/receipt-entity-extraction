"""Receipt pipeline used by the app: photo -> deskew -> OCR -> digit fix -> BiLSTM + LR -> 4 fields.

Every step is the version chosen on validation in notebooks 05 and 08:
  - deskew only (Test D2: tied with the full clean-up, 50x faster)
  - PaddleOCR PP-OCRv5 mobile, English recogniser (best of 4 OCR models)
  - digit fix for postcodes, amounts and dates (validation: ADDRESS +4.7)
  - OCR-trained BiLSTM-CRF (3 seeds) + LR, probabilities averaged
  - post-processing v3 from receipt_utils
"""
import re
import time
from pathlib import Path

import cv2
import joblib
import numpy as np
import torch

import bilstm_crf as B
import receipt_utils as U

FIELDS = ["COMPANY", "ADDRESS", "DATE", "TOTAL"]


# ---------- 1. photo checks and deskew (Test D / D2) ----------
def sharpness(img):
    """Variance of the Laplacian: low = blurry."""
    return float(cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())


def estimate_skew(gray, max_angle=10, step=0.5):
    """Angle (degrees) that makes the text rows line up best (projection profile)."""
    small = cv2.resize(gray, (400, int(400 * gray.shape[0] / gray.shape[1])))
    ink = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    h, w = ink.shape
    best, best_angle = -1, 0.0
    for a in np.arange(-max_angle, max_angle + step, step):
        rotated = cv2.warpAffine(ink, cv2.getRotationMatrix2D((w / 2, h / 2), a, 1.0), (w, h))
        score = np.var(rotated.sum(axis=1))
        if score > best:
            best, best_angle = score, a
    return float(best_angle)


def deskew(img):
    """Only fix the rotation. Colour, size and sharpness stay as they are."""
    angle = estimate_skew(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    if abs(angle) >= 0.5:
        h, w = img.shape[:2]
        img = cv2.warpAffine(img, cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0), (w, h),
                             flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255))
    return img, angle


# ---------- 2. digit fix for OCR text (notebook 05) ----------
LOOK = str.maketrans({"O": "0", "o": "0", "Q": "0", "D": "0", "S": "5", "s": "5",
                      "I": "1", "l": "1", "|": "1", "Z": "2", "z": "2"})
PATTERNS = [re.compile(p) for p in [
    r"^\d{5,6}[,.]?$",                          # postcode
    r"^(RM)?\d{1,6}[.,]\d{2}$",                 # amount
    r"^\d{1,2}[/\-.]\d{1,2}[/\-.]\d{2,4}$"]]    # date


def fix_word(w):
    if not any(c.isdigit() for c in w):
        return w
    cand = w[:2] + w[2:].translate(LOOK) if w.upper().startswith("RM") else w.translate(LOOK)
    return cand if cand != w and any(p.match(cand) for p in PATTERNS) else w


def fix_line(text):
    return " ".join(fix_word(w) for w in text.split(" "))


# ---------- 3. the extractor ----------
class ReceiptExtractor:
    def __init__(self, root, seeds=(42, 1, 2), blur_threshold=50):
        models = Path(root) / "models"
        self.bilstms = []
        for s in seeds:
            ck = torch.load(models / f"bilstm_ocrtrained_seed{s}.pt", map_location="cpu", weights_only=False)
            m = B.BiLSTMCRF(len(ck["word2id"]), len(ck["char2id"]), ck["n_feats"], len(ck["tags"]),
                            char_dropout=ck["char_dropout"])
            m.load_state_dict(ck["state"])
            m.eval()
            self.bilstms.append((m, ck["word2id"], ck["char2id"]))
        self.tags = ck["tags"]
        self.feats, self.clf = joblib.load(models / "lr_lines_ocr.joblib")
        self.lr_order = [list(self.clf.classes_).index(l) for l in U.LABELS5]
        self.blur_threshold = blur_threshold
        self._ocr = None

    @property
    def ocr(self):
        """PaddleOCR is loaded on first use (it takes a few seconds)."""
        if self._ocr is None:
            from paddleocr import PaddleOCR
            self._ocr = PaddleOCR(text_detection_model_name="PP-OCRv5_mobile_det",
                                  text_recognition_model_name="en_PP-OCRv5_mobile_rec",
                                  use_doc_orientation_classify=False, use_doc_unwarping=False,
                                  use_textline_orientation=False, enable_mkldnn=False)
        return self._ocr

    def read_text(self, img):
        res = self.ocr.predict(img)[0]
        return [{"text": fix_line(t), "box": [int(v) for v in b]}
                for t, b in zip(res["rec_texts"], res["rec_boxes"])]

    def probabilities(self, rec):
        """(n_words, 5) probabilities: mean of 3 BiLSTM seeds, then averaged with LR."""
        rid = rec["id"]
        tab = U.full_table([rec])
        P_lr = {rid: self.clf.predict_proba(self.feats.transform(tab))[:, self.lr_order]}
        P_bi = [B.predict_P5(m, B.encode([rec], w2i, c2i, self.tags), self.tags, "cpu")[0]
                for m, w2i, c2i in self.bilstms]
        return B.average_P(B.average_P(*P_bi), P_lr)[rid]

    def extract(self, image_bgr, rid="upload"):
        t0 = time.time()
        sharp = sharpness(image_bgr)
        img, angle = deskew(image_bgr)
        H, W = img.shape[:2]
        lines = self.read_text(img)
        t_ocr = time.time() - t0

        out = {"fields": {f: "" for f in FIELDS}, "field_boxes": {f: [] for f in FIELDS},
               "image": img, "angle": angle, "sharpness": round(sharp, 1),
               "blurry": sharp < self.blur_threshold, "lines": [l["text"] for l in lines], "n_words": 0}
        if lines:
            rec = U.lines_to_record(rid, lines, W, H, uppercase=True)
            if rec["words"]:
                P = self.probabilities(rec)
                out["fields"] = {f: U.extract_fields_v3(rec, P, U.LABELS5)[f] for f in FIELDS}
                top = P.argmax(axis=1)
                for f in FIELDS:
                    k = U.LABELS5.index(f)
                    out["field_boxes"][f] = [[int(x0 * W / 1000), int(y0 * H / 1000), int(x1 * W / 1000), int(y1 * H / 1000)]
                                             for (x0, y0, x1, y1), t in zip(rec["boxes"], top) if t == k]
                out["n_words"] = len(rec["words"])
        out["seconds"] = {"ocr": round(t_ocr, 1), "total": round(time.time() - t0, 1)}
        return out
