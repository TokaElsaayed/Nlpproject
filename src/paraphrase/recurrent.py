"""Recurrent paraphrase classifier shared by the RNN, LSTM and GRU notebooks.

Architecture (identical for all three; only the recurrent cell changes):
    GloVe-300d embeddings (frozen or fine-tuned)
    -> bidirectional {RNN | LSTM | GRU} encoder (shared weights for both sentences)
    -> [cross_attention=True, ESIM-style] soft alignment of every word with the other
       sentence, local inference features [a, a~, a-a~, a*a~] -> projection ->
       second bidirectional {RNN | LSTM | GRU} (composition layer)
    -> masked max + mean pooling           => vectors u, v
    -> symmetric pair features [u+v, |u-v|, u*v]   (order-invariant: f(A,B) = f(B,A))
    -> MLP -> 1 logit, sigmoid
"""
from __future__ import annotations

import copy
import json
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from .common import MODEL_DIR, SEED, compute_metrics, set_seed, tokenize
from .embeddings import Vocab, load_glove


@dataclass
class RNNConfig:
    cell: str = "lstm"            # rnn | lstm | gru
    hidden: int = 128
    layers: int = 1
    dropout: float = 0.3
    max_len: int = 64
    batch_size: int = 128
    lr: float = 1e-3
    weight_decay: float = 0.0
    max_epochs: int = 12
    patience: int = 3
    grad_clip: float = 5.0
    freeze_embeddings: bool = True
    # False = plain siamese encoder (models saved before this option load unchanged);
    # the notebooks set True: ESIM-style cross-attention between the two sentences.
    cross_attention: bool = False


class SiameseRNN(nn.Module):
    def __init__(self, emb: np.ndarray, cfg: RNNConfig):
        super().__init__()
        self.cfg = cfg
        self.emb = nn.Embedding.from_pretrained(torch.from_numpy(emb), freeze=cfg.freeze_embeddings,
                                                padding_idx=0)
        rnn_cls = {"rnn": nn.RNN, "lstm": nn.LSTM, "gru": nn.GRU}[cfg.cell]
        self.rnn = rnn_cls(emb.shape[1], cfg.hidden, num_layers=cfg.layers, batch_first=True,
                           bidirectional=True, dropout=cfg.dropout if cfg.layers > 1 else 0.0)
        self.drop = nn.Dropout(cfg.dropout)
        if cfg.cross_attention:
            # ESIM-style: [a, a~, a-a~, a*a~] (4 x 2H) -> H -> composition BiRNN (same cell type)
            self.proj = nn.Sequential(nn.Linear(8 * cfg.hidden, cfg.hidden), nn.ReLU())
            self.comp = rnn_cls(cfg.hidden, cfg.hidden, num_layers=1, batch_first=True, bidirectional=True)
        d = 2 * cfg.hidden * 2                     # bi-directional x (max, mean)
        self.head = nn.Sequential(nn.Linear(3 * d, 256), nn.ReLU(), nn.Dropout(cfg.dropout),
                                  nn.Linear(256, 1))

    @staticmethod
    def _run(rnn, e, lengths):
        packed = pack_padded_sequence(e, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = rnn(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=e.size(1))
        return out

    @staticmethod
    def _mask(x, lengths):
        return (torch.arange(x.size(1), device=x.device)[None, :] < lengths[:, None]).unsqueeze(-1)

    @staticmethod
    def _pool(out, mask, lengths):
        mx = out.masked_fill(~mask, -1e4).max(1).values
        mean = (out * mask).sum(1) / lengths[:, None].clamp(min=1)
        return torch.cat([mx, mean], dim=-1)

    def encode(self, x, lengths):
        """Sentence vector without looking at the other sentence (siamese mode)."""
        out = self._run(self.rnn, self.drop(self.emb(x)), lengths)
        return self._pool(out, self._mask(x, lengths), lengths)

    def _cross(self, x1, l1, x2, l2):
        """ESIM: soft-align every word with the other sentence, compose, pool."""
        m1, m2 = self._mask(x1, l1), self._mask(x2, l2)              # (B, L, 1)
        a = self._run(self.rnn, self.drop(self.emb(x1)), l1)         # (B, La, 2H)
        b = self._run(self.rnn, self.drop(self.emb(x2)), l2)         # (B, Lb, 2H)
        e = torch.bmm(a, b.transpose(1, 2))                          # (B, La, Lb)
        a_t = torch.bmm(torch.softmax(e.masked_fill(~m2.transpose(1, 2), -1e4), -1), b)
        b_t = torch.bmm(torch.softmax(e.transpose(1, 2).masked_fill(~m1.transpose(1, 2), -1e4), -1), a)
        fa = self.proj(torch.cat([a, a_t, a - a_t, a * a_t], -1))
        fb = self.proj(torch.cat([b, b_t, b - b_t, b * b_t], -1))
        u = self._pool(self._run(self.comp, self.drop(fa), l1), m1, l1)
        v = self._pool(self._run(self.comp, self.drop(fb), l2), m2, l2)
        return u, v

    def forward(self, x1, l1, x2, l2):
        if self.cfg.cross_attention:
            u, v = self._cross(x1, l1, x2, l2)
        else:
            u, v = self.encode(x1, l1), self.encode(x2, l2)
        # same weights for both sides + symmetric features  =>  f(A, B) == f(B, A)
        feats = torch.cat([u + v, (u - v).abs(), u * v], dim=-1)
        return self.head(self.drop(feats)).squeeze(-1)


# ----------------------------------------------------------------------------- data
def _encode_frame(df, vocab: Vocab, max_len: int):
    a = [vocab.encode(tokenize(s), max_len) for s in df.sentence1]
    b = [vocab.encode(tokenize(s), max_len) for s in df.sentence2]
    return a, b


def _pad(seqs, device):
    lens = torch.tensor([len(s) for s in seqs], dtype=torch.long)
    out = torch.zeros(len(seqs), int(lens.max()), dtype=torch.long)
    for i, s in enumerate(seqs):
        out[i, : len(s)] = torch.tensor(s)
    return out.to(device), lens.to(device)


def _batches(a, b, y, batch_size, shuffle, rng=None):
    idx = np.arange(len(a))
    if shuffle:
        rng.shuffle(idx)
    for i in range(0, len(idx), batch_size):
        j = idx[i: i + batch_size]
        yield [a[k] for k in j], [b[k] for k in j], (y[j] if y is not None else None)


@torch.no_grad()
def predict_proba_encoded(model, a, b, device, batch_size=512):
    model.eval()
    probs = []
    for xa, xb, _ in _batches(a, b, None, batch_size, shuffle=False):
        x1, l1 = _pad(xa, device)
        x2, l2 = _pad(xb, device)
        probs.append(torch.sigmoid(model(x1, l1, x2, l2)).float().cpu().numpy())
    return np.concatenate(probs) if probs else np.zeros(0)


# ----------------------------------------------------------------------------- training
def train_siamese(splits, cfg: RNNConfig, device=None, glove=None, verbose=True):
    """Train on splits['train'], early-stop on splits['val'] accuracy. Test data is untouched."""
    set_seed(SEED)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    glove_index, glove_mat = glove or load_glove()
    tr, va = splits["train"], splits["val"]
    vocab = Vocab.build((tokenize(s) for s in np.concatenate([tr.sentence1.values, tr.sentence2.values])),
                        glove_index)
    emb, coverage = vocab.embedding_matrix(glove_index, glove_mat)
    model = SiameseRNN(emb, cfg).to(device)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=cfg.lr,
                           weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=1)
    loss_fn = nn.BCEWithLogitsLoss()

    tr_a, tr_b = _encode_frame(tr, vocab, cfg.max_len)
    va_a, va_b = _encode_frame(va, vocab, cfg.max_len)
    ytr = tr.label.values.astype(np.float32)
    rng = np.random.default_rng(SEED)

    history, best, best_state, bad = [], -1.0, None, 0
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if verbose:
        print(f"[{cfg.cell.upper()}] vocab={len(vocab):,}  GloVe coverage={coverage:.1%}  "
              f"trainable params={n_params:,}  train={len(tr):,}  val={len(va):,}  device={device}")
    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for xa, xb, yb in _batches(tr_a, tr_b, ytr, cfg.batch_size, True, rng):
            x1, l1 = _pad(xa, device)
            x2, l2 = _pad(xb, device)
            y = torch.from_numpy(yb).to(device)
            loss = loss_fn(model(x1, l1, x2, l2), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            tot += loss.item() * len(yb)
            n += len(yb)
        vprob = predict_proba_encoded(model, va_a, va_b, device)
        vm = compute_metrics(va.label.values, vprob)
        sched.step(vm["accuracy"])
        history.append({"epoch": epoch, "train_loss": tot / n, "val_accuracy": vm["accuracy"],
                        "val_f1": vm["f1"], "val_auc": vm["roc_auc"], "seconds": time.time() - t0})
        if verbose:
            print(f"  epoch {epoch:2d}  loss {tot / n:.4f}  val acc {vm['accuracy']:.4f}  "
                  f"val F1 {vm['f1']:.4f}  ({time.time() - t0:.0f}s)")
        if vm["accuracy"] > best + 1e-4:
            best, bad = vm["accuracy"], 0
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
        else:
            bad += 1
            if bad >= cfg.patience:
                if verbose:
                    print(f"  early stopping (best val acc {best:.4f})")
                break
    model.load_state_dict(best_state)
    return model, vocab, history


# ----------------------------------------------------------------------------- persistence / predictor
def save_siamese(model, vocab, name: str):
    d = MODEL_DIR / name
    d.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), d / "model.pt")
    with open(d / "config.json", "w") as f:
        json.dump(asdict(model.cfg), f)
    with open(d / "vocab.json", "w", encoding="utf-8") as f:
        json.dump(vocab.to_json(), f)
    return d


def load_siamese(name: str, device=None):
    from .common import find_model_dir

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    d = find_model_dir(name)
    with open(d / "config.json") as f:
        cfg = RNNConfig(**json.load(f))
    with open(d / "vocab.json", encoding="utf-8") as f:
        vocab = Vocab(json.load(f))
    state = torch.load(d / "model.pt", map_location="cpu")
    model = SiameseRNN(np.zeros(tuple(state["emb.weight"].shape), dtype=np.float32), cfg)
    model.load_state_dict(state)
    return model.to(device).eval(), vocab


def make_predictor(model, vocab, device=None):
    device = device or next(model.parameters()).device

    def predict(s1: str, s2: str) -> float:
        """P(paraphrase) for ANY two pieces of text."""
        from .common import clean_text

        a = [vocab.encode(tokenize(clean_text(s1)), model.cfg.max_len)]
        b = [vocab.encode(tokenize(clean_text(s2)), model.cfg.max_len)]
        return float(predict_proba_encoded(model, a, b, device)[0])

    return predict


def predict_frame(model, vocab, df, device=None):
    device = device or next(model.parameters()).device
    a, b = _encode_frame(df, vocab, model.cfg.max_len)
    return predict_proba_encoded(model, a, b, device)
