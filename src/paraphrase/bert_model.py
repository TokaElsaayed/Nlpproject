"""BERT cross-encoder paraphrase classifier: [CLS] s1 [SEP] s2 [SEP] -> linear -> 2 classes."""
from __future__ import annotations

import copy
import json
import math
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch

from .common import MODEL_DIR, SEED, canonical_order, clean_text, compute_metrics, set_seed


@dataclass
class BertConfig:
    model_name: str = "bert-base-uncased"
    max_len: int = 128
    batch_size: int = 16
    grad_accum: int = 2
    lr: float = 3e-5
    epochs: int = 2
    warmup_ratio: float = 0.06
    weight_decay: float = 0.01
    freeze_embeddings: bool = False
    freeze_layers: int = 0           # freeze the bottom-k encoder layers (GPU-memory budget)
    fp16: bool = True
    grad_checkpointing: bool = False
    evals_per_epoch: int = 2


def _load(cfg: BertConfig, path=None):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    src = path or cfg.model_name
    tok = AutoTokenizer.from_pretrained(src)
    model = AutoModelForSequenceClassification.from_pretrained(src, num_labels=2)
    return tok, model


def _freeze(model, cfg: BertConfig):
    base = model.base_model
    if cfg.freeze_embeddings:
        for p in base.embeddings.parameters():
            p.requires_grad = False
    for layer in base.encoder.layer[: cfg.freeze_layers]:
        for p in layer.parameters():
            p.requires_grad = False
    if cfg.grad_checkpointing:
        model.gradient_checkpointing_enable()


def _encode(tok, df, max_len):
    enc = tok(list(df.sentence1.values), list(df.sentence2.values), truncation=True,
              max_length=max_len)
    return enc["input_ids"], enc["token_type_ids"]


def _collate(ids, tts, idx, device):
    L = max(len(ids[i]) for i in idx)
    x = torch.zeros(len(idx), L, dtype=torch.long)
    t = torch.zeros(len(idx), L, dtype=torch.long)
    m = torch.zeros(len(idx), L, dtype=torch.long)
    for r, i in enumerate(idx):
        n = len(ids[i])
        x[r, :n] = torch.tensor(ids[i])
        t[r, :n] = torch.tensor(tts[i])
        m[r, :n] = 1
    return x.to(device), t.to(device), m.to(device)


def _length_grouped_batches(lengths, batch_size, rng, group=50):
    """Shuffle, then sort inside mega-batches so batches have similar lengths (less padding)."""
    idx = rng.permutation(len(lengths))
    mega = batch_size * group
    batches = []
    for i in range(0, len(idx), mega):
        chunk = sorted(idx[i: i + mega], key=lambda k: lengths[k])
        batches += [chunk[j: j + batch_size] for j in range(0, len(chunk), batch_size)]
    rng.shuffle(batches)
    return batches


@torch.no_grad()
def _predict(model, ids, tts, device, batch_size=128, fp16=True):
    model.eval()
    order = np.argsort([len(x) for x in ids])
    probs = np.empty(len(ids), dtype=np.float32)
    for i in range(0, len(order), batch_size):
        idx = order[i: i + batch_size]
        x, t, m = _collate(ids, tts, idx, device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=fp16 and device.type == "cuda"):
            logits = model(input_ids=x, token_type_ids=t, attention_mask=m).logits
        probs[idx] = torch.softmax(logits.float(), -1)[:, 1].cpu().numpy()
    return probs


def train_bert(splits, cfg: BertConfig, device=None, verbose=True):
    """Fine-tune on splits['train']; model selection on splits['val'] accuracy."""
    set_seed(SEED)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    tok, model = _load(cfg)
    _freeze(model, cfg)
    model.to(device)
    tr, va = splits["train"], splits["val"]
    tr_ids, tr_tt = _encode(tok, tr, cfg.max_len)
    va_ids, va_tt = _encode(tok, va, cfg.max_len)
    ytr = torch.tensor(tr.label.values, dtype=torch.long)
    lengths = [len(x) for x in tr_ids]

    params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    no_decay = ("bias", "LayerNorm.weight")
    opt = torch.optim.AdamW([
        {"params": [p for n, p in params if not any(k in n for k in no_decay)], "weight_decay": cfg.weight_decay},
        {"params": [p for n, p in params if any(k in n for k in no_decay)], "weight_decay": 0.0},
    ], lr=cfg.lr)
    steps_per_epoch = math.ceil(len(tr) / cfg.batch_size / cfg.grad_accum)
    total = steps_per_epoch * cfg.epochs
    warm = int(cfg.warmup_ratio * total)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(1, warm) if s < warm else max(0.0, (total - s) / max(1, total - warm)))
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.fp16 and device.type == "cuda")
    rng = np.random.default_rng(SEED)

    n_train = sum(p.numel() for _, p in params)
    if verbose:
        print(f"[BERT] {cfg.model_name}  trainable params={n_train:,}  train={len(tr):,}  "
              f"val={len(va):,}  optimizer steps={total:,}  device={device}")
    history, best, best_state, step = [], -1.0, None, 0
    t_start = time.time()
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        batches = _length_grouped_batches(lengths, cfg.batch_size, rng)
        eval_points = set(int(len(batches) * k / cfg.evals_per_epoch) - 1
                          for k in range(1, cfg.evals_per_epoch + 1))
        run_loss, run_n = 0.0, 0
        for bi, idx in enumerate(batches):
            x, t, m = _collate(tr_ids, tr_tt, idx, device)
            y = ytr[idx].to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16,
                                enabled=cfg.fp16 and device.type == "cuda"):
                loss = model(input_ids=x, token_type_ids=t, attention_mask=m, labels=y).loss
            scaler.scale(loss / cfg.grad_accum).backward()
            run_loss += loss.item() * len(idx)
            run_n += len(idx)
            if (bi + 1) % cfg.grad_accum == 0 or bi == len(batches) - 1:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
                step += 1
            if bi in eval_points:
                vprob = _predict(model, va_ids, va_tt, device, fp16=cfg.fp16)
                vm = compute_metrics(va.label.values, vprob)
                history.append({"epoch": epoch, "step": step, "train_loss": run_loss / max(1, run_n),
                                "val_accuracy": vm["accuracy"], "val_f1": vm["f1"],
                                "val_auc": vm["roc_auc"], "elapsed_min": (time.time() - t_start) / 60})
                if verbose:
                    print(f"  epoch {epoch} step {step:5d}  loss {run_loss / max(1, run_n):.4f}  "
                          f"val acc {vm['accuracy']:.4f}  val F1 {vm['f1']:.4f}  "
                          f"({(time.time() - t_start) / 60:.1f} min)", flush=True)
                run_loss, run_n = 0.0, 0
                if vm["accuracy"] > best:
                    best = vm["accuracy"]
                    best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
                model.train()
    model.load_state_dict(best_state)
    model.eval()
    if verbose:
        print(f"  best val acc {best:.4f}; total {(time.time() - t_start) / 60:.1f} min")
    return model, tok, history


def predict_frame(model, tok, df, max_len=128, device=None):
    device = torch.device(device or next(model.parameters()).device)
    ids, tts = _encode(tok, df, max_len)
    return _predict(model, ids, tts, device)


def make_predictor(model, tok, max_len=128):
    device = next(model.parameters()).device

    def predict(s1: str, s2: str) -> float:
        """P(paraphrase) for ANY two pieces of text."""
        a, b = canonical_order(clean_text(s1), clean_text(s2))
        enc = tok([a], [b], truncation=True, max_length=max_len)
        return float(_predict(model, enc["input_ids"], enc["token_type_ids"], device)[0])

    return predict


def save_bert(model, tok, cfg: BertConfig, name: str):
    d = MODEL_DIR / name
    d.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(d)
    tok.save_pretrained(d)
    with open(d / "train_config.json", "w") as f:
        json.dump(asdict(cfg), f)
    return d


def load_bert(name: str, device=None):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from .common import find_model_dir

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    d = find_model_dir(name)
    tok = AutoTokenizer.from_pretrained(d)
    model = AutoModelForSequenceClassification.from_pretrained(d).to(device).eval()
    return model, tok
