"""BiLSTM-CRF code from notebook 04 as a reusable module (Kaggle runs, OCR notebook, app).

Same model, inputs and training as notebook 04. char_dropout=0 → v1, char_dropout=0.5 → v2.
"""
import copy, random, re, time
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchcrf import CRF

import receipt_utils as U

MAX_CHARS = 20

# ---------------------------------------------------------------- vocabulary and inputs
def norm_word(w):
    return re.sub(r"\d", "0", w.upper())

def build_vocab(train_recs, min_count=2):
    counts = Counter(norm_word(w) for r in train_recs for w in r["words"])
    word2id = {"<PAD>": 0, "<UNK>": 1}
    for w, c in counts.most_common():
        if c >= min_count:
            word2id[w] = len(word2id)
    char2id = {"<PAD>": 0, "<UNK>": 1}
    for ch, _ in Counter(ch for r in train_recs for w in r["words"] for ch in w).most_common():
        char2id[ch] = len(char2id)
    return word2id, char2id

def encode(recs, word2id, char2id, tags):
    tag2id = {t: i for i, t in enumerate(tags)}
    tab = U.full_table(recs)
    feats = tab[U.NUMERIC].to_numpy(dtype="float32")
    out, start = [], 0
    for r in recs:
        n = len(r["words"])
        out.append({
            "id": r["id"],
            "words": [word2id.get(norm_word(w), 1) for w in r["words"]],
            "chars": [[char2id.get(c, 1) for c in w[:MAX_CHARS]] or [1] for w in r["words"]],
            "feats": feats[start:start + n],
            "tags": [tag2id.get(t, 0) for t in r.get("tags", ["O"] * n)],
            "weight": float(r.get("sample_weight", 1.0)),
        })
        start += n
    assert start == len(tab)
    return out

def collate(batch):
    B = len(batch)
    L = max(len(x["words"]) for x in batch)
    C = max(len(c) for x in batch for c in x["chars"])
    words = torch.zeros(B, L, dtype=torch.long)
    chars = torch.zeros(B, L, C, dtype=torch.long)
    feats = torch.zeros(B, L, batch[0]["feats"].shape[1])
    tags = torch.zeros(B, L, dtype=torch.long)
    mask = torch.zeros(B, L, dtype=torch.bool)
    for i, x in enumerate(batch):
        n = len(x["words"])
        words[i, :n] = torch.tensor(x["words"])
        for j, c in enumerate(x["chars"]):
            chars[i, j, :len(c)] = torch.tensor(c)
        feats[i, :n] = torch.from_numpy(x["feats"])
        tags[i, :n] = torch.tensor(x["tags"])
        mask[i, :n] = True
    return {"ids": [x["id"] for x in batch], "words": words, "chars": chars, "feats": feats,
            "tags": tags, "mask": mask, "weight": torch.tensor([x["weight"] for x in batch])}

def to_dev(b, device):
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in b.items()}

# ---------------------------------------------------------------- model
class CharCNN(nn.Module):
    def __init__(self, n_chars, char_dim=30, out_dim=50, kernel=3):
        super().__init__()
        self.emb = nn.Embedding(n_chars, char_dim, padding_idx=0)
        self.conv = nn.Conv1d(char_dim, out_dim, kernel_size=kernel, padding=1)

    def forward(self, chars):
        B, L, C = chars.shape
        x = self.emb(chars.view(B * L, C))
        x = torch.relu(self.conv(x.transpose(1, 2)))
        return x.max(dim=2).values.view(B, L, -1)

class BiLSTMCRF(nn.Module):
    def __init__(self, n_words, n_chars, n_feats, n_tags, word_dim=100, char_out=50, hidden=128,
                 dropout=0.5, word_dropout=0.15, char_dropout=0.0):
        super().__init__()
        self.word_emb = nn.Embedding(n_words, word_dim, padding_idx=0)
        self.char_cnn = CharCNN(n_chars, out_dim=char_out)
        self.drop = nn.Dropout(dropout)
        self.lstm = nn.LSTM(word_dim + char_out + n_feats, hidden, batch_first=True, bidirectional=True)
        self.to_tags = nn.Linear(2 * hidden, n_tags)
        self.crf = CRF(n_tags, batch_first=True)
        self.word_dropout, self.char_dropout = word_dropout, char_dropout

    def emissions(self, b):
        words, chars = b["words"], b["chars"]
        if self.training and self.word_dropout > 0:
            hide = (torch.rand(words.shape, device=words.device) < self.word_dropout) & b["mask"]
            words = words.masked_fill(hide, 1)
            if self.char_dropout > 0:
                hide_c = hide & (torch.rand(words.shape, device=words.device) < self.char_dropout)
                chars = chars.masked_fill(hide_c.unsqueeze(-1), 0)
                chars[:, :, 0] = torch.where(hide_c, torch.ones_like(chars[:, :, 0]), chars[:, :, 0])
        x = torch.cat([self.word_emb(words), self.char_cnn(chars), b["feats"]], dim=-1)
        x, _ = self.lstm(self.drop(x))
        return self.to_tags(self.drop(x))

    def loss(self, b):
        ll = self.crf(self.emissions(b), b["tags"], mask=b["mask"], reduction="none")
        return -(ll * b["weight"]).sum() / b["weight"].sum()

    @torch.no_grad()
    def predict(self, b):
        em = self.emissions(b)
        return self.crf.decode(em, mask=b["mask"]), torch.softmax(em, dim=-1)

# ---------------------------------------------------------------- predictions → post-processing v3
def to_P5(path, probs, tags):
    lab = [t[2:] if t != "O" else "O" for t in tags]
    n = len(path)
    p = probs[:n].cpu().numpy()
    P = np.zeros((n, len(U.LABELS5)))
    for k, l in enumerate(lab):
        P[:, U.LABELS5.index(l)] += p[:, k]
    chosen = np.eye(len(U.LABELS5))[[U.LABELS5.index(lab[t]) for t in path]]
    return np.where(chosen == 1, 0.5 + 0.5 * P, 0.49 * P)

def predict_P5(model, enc_list, tags, device, batch_size=32):
    """{receipt id: (n_words, 5) probabilities}, {receipt id: CRF tags}."""
    model.eval()
    P, T = {}, {}
    for b in DataLoader(enc_list, batch_size=batch_size, shuffle=False, collate_fn=collate):
        b = to_dev(b, device)
        paths, probs = model.predict(b)
        for i, rid in enumerate(b["ids"]):
            P[rid] = to_P5(paths[i], probs[i], tags)
            T[rid] = [tags[t] for t in paths[i]]
    return P, T

def fields_from_P(recs, P):
    return {r["id"]: U.extract_fields_v3(r, P[r["id"]], U.LABELS5) for r in recs}

def average_P(*P_dicts, weights=None):
    weights = weights or [1 / len(P_dicts)] * len(P_dicts)
    return {rid: sum(w * P[rid] for w, P in zip(weights, P_dicts)) for rid in P_dicts[0]}

# ---------------------------------------------------------------- training
def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

@torch.no_grad()
def _mean_loss(model, enc_list, device):
    model.eval()
    tot = 0.0
    for b in DataLoader(enc_list, batch_size=32, shuffle=False, collate_fn=collate):
        tot += model.loss(to_dev(b, device)).item() * len(b["ids"])
    return tot / len(enc_list)

def train_model(model, train_enc, device, tags, val_recs=None, val_enc=None, max_epochs=60, patience=8,
                lr=1e-3, batch_size=16, fixed_epochs=None, seed=42, verbose=True):
    """With validation: early stopping on all fields / all 4 (post-processing v3).
    Without validation: train exactly fixed_epochs epochs."""
    set_seed(seed)
    loader = DataLoader(train_enc, batch_size=batch_size, shuffle=True, collate_fn=collate)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    hist, best_key, best_state, bad = [], (-1, -1), None, 0
    t_start = time.time()
    for epoch in range(1, (fixed_epochs or max_epochs) + 1):
        t0 = time.time()
        model.train()
        total = 0.0
        for b in loader:
            b = to_dev(b, device)
            opt.zero_grad()
            loss = model.loss(b)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            total += loss.item() * len(b["ids"])
        row = {"epoch": epoch, "train loss": round(total / len(train_enc), 1)}
        if val_enc is not None and fixed_epochs is None:
            P, _ = predict_P5(model, val_enc, tags, device)
            t = U.summary_table(U.score_predictions(val_recs, fields_from_P(val_recs, P)))
            row.update({"val loss": round(_mean_loss(model, val_enc, device), 1),
                        **{f: t.loc[f, "exact"] for f in U.ENT},
                        "all fields": t.loc["ALL FIELDS", "exact"], "all 4": t.loc["ALL 4 CORRECT", "exact"]})
            key = (row["all fields"], row["all 4"])
            if key > best_key:
                best_key, best_state, bad = key, copy.deepcopy(model.state_dict()), 0
            else:
                bad += 1
        row["sec"] = round(time.time() - t0)
        hist.append(row)
        if verbose:
            print(" | ".join(f"{k} {v}" for k, v in row.items()) + ("  ← best" if best_state is not None and bad == 0 else ""))
        if fixed_epochs is None and val_enc is not None and bad >= patience:
            if verbose:
                print(f"Early stopping: no improvement for {patience} epochs.")
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    if verbose:
        print(f"Total {(time.time() - t_start) / 60:.1f} min")
    return model, hist

# ---------------------------------------------------------------- company-name swapping (notebook 03, Cell 10)
def word_shape(w):
    s = re.sub(r"\d", "d", re.sub(r"[a-z]", "x", re.sub(r"[A-Z]", "X", w)))
    return re.sub(r"(.)\1{3,}", r"\1\1\1", s)

def company_span(r):
    idx = [i for i, t in enumerate(r["tags"]) if t.endswith("COMPANY")]
    return idx if idx and idx[-1] - idx[0] + 1 == len(idx) else None

def swap_company(r, donor):
    idx = company_span(r)
    m, n = len(idx), len(donor)
    slot = [min(j * m // n, m - 1) for j in range(n)]
    words, boxes, lines, rows = [], [], [], []
    for s in range(m):
        js = [j for j in range(n) if slot[j] == s]
        if not js:
            continue
        x0, y0, x1, y1 = r["boxes"][idx[s]]
        total, x = sum(len(donor[j]) + 1 for j in js), x0
        for j in js:
            w = (x1 - x0) * (len(donor[j]) + 1) / total
            words.append(donor[j]); boxes.append([round(x), y0, round(x + w), y1]); x += w
            lines.append(r["line_ids"][idx[s]]); rows.append(r["row_ids"][idx[s]])
    a, b = idx[0], idx[-1] + 1
    out = dict(r)
    out["id"] = r["id"] + "_aug"
    out["words"] = r["words"][:a] + words + r["words"][b:]
    out["boxes"] = r["boxes"][:a] + boxes + r["boxes"][b:]
    out["line_ids"] = r["line_ids"][:a] + lines + r["line_ids"][b:]
    out["row_ids"] = r["row_ids"][:a] + rows + r["row_ids"][b:]
    out["tags"] = r["tags"][:a] + ["B-COMPANY"] + ["I-COMPANY"] * (len(words) - 1) + r["tags"][b:]
    out["shapes"] = [word_shape(w) for w in out["words"]]
    out["sample_weight"] = r.get("sample_weight", 1.0) * 0.5
    return out

def make_swapped(train_recs, seed=42):
    """One copy of each training receipt with another training shop's company name."""
    rng = random.Random(seed)
    donors = {}
    for r in train_recs:
        idx = company_span(r)
        if idx:
            donors.setdefault(r["shop"], [r["words"][i] for i in idx])
    donor_list = list(donors.items())
    out = []
    for r in train_recs:
        if company_span(r) is None:
            continue
        shop, name = rng.choice(donor_list)
        while shop == r["shop"]:
            shop, name = rng.choice(donor_list)
        out.append(swap_company(r, name))
    return out

# ---------------------------------------------------------------- save / load
def save_model(path, model, word2id, char2id, tags, extra=None):
    cfg = {"n_feats": len(U.NUMERIC), "tags": tags, "word_dropout": model.word_dropout,
           "char_dropout": model.char_dropout, **(extra or {})}
    torch.save({"state_dict": model.state_dict(), "word2id": word2id, "char2id": char2id, "config": cfg}, path)

def load_model(path, device="cpu"):
    ck = torch.load(path, map_location=device)
    cfg = ck["config"]
    m = BiLSTMCRF(len(ck["word2id"]), len(ck["char2id"]), cfg["n_feats"], len(cfg["tags"]),
                  word_dropout=cfg["word_dropout"], char_dropout=cfg["char_dropout"]).to(device)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m, ck["word2id"], ck["char2id"], cfg["tags"]