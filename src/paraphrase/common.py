"""Shared configuration, data access, text utilities and evaluation helpers.

Every model notebook imports from here so that all five models use exactly the
same splits, the same metrics and the same cross-dataset protocol.
"""
from __future__ import annotations

import json
import os
import random
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------------------
# Paths. Heavy artefacts (raw data, embeddings, model weights, HF cache) live on DATA_ROOT,
# small artefacts (metrics JSON, figures) live inside the project.
# --------------------------------------------------------------------------------------
ON_KAGGLE = Path("/kaggle/working").exists()
PROJECT_ROOT = Path(os.environ.get("NLP_PROJECT_ROOT", "/kaggle/working" if ON_KAGGLE
                                    else str(Path(__file__).resolve().parents[2])))
# On Kaggle, everything under /kaggle/working becomes the notebook's saved output, so only
# models + processed data + results go there; downloads/caches go to /tmp (not saved).
DATA_ROOT = Path(os.environ.get("NLP_DATA_ROOT",
                                "/kaggle/working/artifacts" if ON_KAGGLE else "D:/nlpproject_data"))
CACHE_ROOT = Path(os.environ.get("NLP_CACHE_ROOT", "/tmp/nlp_cache" if ON_KAGGLE else str(DATA_ROOT)))
RAW_DIR = CACHE_ROOT / "raw"
EMB_DIR = CACHE_ROOT / "embeddings"
PROC_DIR = DATA_ROOT / "processed"
MODEL_DIR = DATA_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"

os.environ.setdefault("HF_HOME", str(CACHE_ROOT / "hf_cache"))

for _d in (RAW_DIR, PROC_DIR, EMB_DIR, MODEL_DIR, RESULTS_DIR, FIG_DIR):
    _d.mkdir(parents=True, exist_ok=True)

UNIFIED_PATH = PROC_DIR / "unified.parquet"

SEED = 42
SOURCES = ["qqp", "mrpc", "paws"]
SOURCE_TYPE = {"qqp": "questions (QQP)", "mrpc": "news (MRPC)", "paws": "adversarial (PAWS)"}

# Cross-dataset generalisation: train on two sources, test on the held-out one.
CROSS_SETTINGS = {
    "heldout_paws": {"train_sources": ["qqp", "mrpc"], "test_source": "paws"},
    "heldout_mrpc": {"train_sources": ["qqp", "paws"], "test_source": "mrpc"},
    "heldout_qqp": {"train_sources": ["mrpc", "paws"], "test_source": "qqp"},
}

# The four required sanity-check examples (expected label: 1 = paraphrase).
EXAMPLES = [
    ("The weather is very beautiful today.", "Today's weather is really nice.", 1),
    ("The cat is sleeping on the sofa.", "The dog is playing in the garden.", 0),
    ("How can I learn Python?", "What is the best way to study Python?", 1),
    ("The company increased its profits this year.",
     "The company reported a decline in annual revenue.", 0),
]


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


# --------------------------------------------------------------------------------------
# Text utilities
# --------------------------------------------------------------------------------------
_WS = re.compile(r"\s+")
_NON_ALNUM = re.compile(r"[^0-9a-z]+")
_TOKEN = re.compile(r"[a-z0-9]+(?=n't)|n't|'[a-z]+|[a-z0-9]+|[^\sa-z0-9]")


def clean_text(s) -> str:
    """Light cleaning that keeps the sentence readable (used for model input)."""
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return ""
    s = unicodedata.normalize("NFKC", str(s))
    # MRPC / PAWS are pre-tokenised ("does n't", "word ,"); undo the most common artefacts.
    s = s.replace(" n't", "n't").replace(" 's", "'s").replace("`` ", '"').replace(" ''", '"')
    s = re.sub(r"\s+([,.;:!?%)])", r"\1", s)
    s = re.sub(r"([($])\s+", r"\1", s)
    return _WS.sub(" ", s).strip()


def normalize_key(s: str) -> str:
    """Aggressive normalisation used only for duplicate / near-duplicate detection:
    lower-case, strip accents and punctuation, collapse whitespace."""
    s = unicodedata.normalize("NFKD", s.lower())
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    return _NON_ALNUM.sub(" ", s).strip()


def canonical_order(s1: str, s2: str) -> tuple[str, str]:
    """Order-normalise a pair so that (A, B) and (B, A) map to the same canonical pair.
    Used both when building the dataset and inside every prediction function."""
    k1, k2 = normalize_key(s1), normalize_key(s2)
    return (s1, s2) if (k1, s1) <= (k2, s2) else (s2, s1)


def tokenize(s: str) -> list[str]:
    """Word tokeniser shared by the RNN / LSTM / GRU / HMM models (GloVe-compatible)."""
    return _TOKEN.findall(s.lower())


# --------------------------------------------------------------------------------------
# Data access
# --------------------------------------------------------------------------------------
def load_unified(verbose: bool = True) -> pd.DataFrame:
    """Load the unified dataset: local file -> attached Kaggle input (output of the data
    notebook) -> deterministic rebuild from the raw corpora. All three give identical splits
    (compare `split_fingerprint`)."""
    import glob

    if UNIFIED_PATH.exists():
        return pd.read_parquet(UNIFIED_PATH)
    hits = sorted(glob.glob("/kaggle/input/**/unified.parquet", recursive=True))
    if hits:
        if verbose:
            print(f"using attached dataset {hits[0]}")
        return pd.read_parquet(hits[0])
    if verbose:
        print("unified dataset not found - building it from the raw corpora (deterministic)")
    from .prepare import build_unified

    return build_unified(save=True, verbose=verbose)[0]


def find_model_dir(name: str) -> Path:
    """A saved model: MODEL_DIR/<name>, else the output of an attached Kaggle notebook."""
    import glob

    d = MODEL_DIR / name
    if d.exists():
        return d
    nested = sorted(MODEL_DIR.glob(f"*/{name}"))   # e.g. models/lstm_model/lstm_standard (Windows "Extract All")
    if nested:
        return nested[0]
    hits = sorted(glob.glob(f"/kaggle/input/**/models/{name}", recursive=True))
    if hits:
        return Path(hits[0])
    raise FileNotFoundError(f"model '{name}' not found in {MODEL_DIR} or /kaggle/input")


def find_results_dirs() -> list[Path]:
    """results/ folders: this run's, plus those of attached Kaggle notebook outputs."""
    import glob

    dirs = [RESULTS_DIR] + sorted(RESULTS_DIR.glob("*_results"))   # local: downloaded zips unzipped as folders
    dirs += [Path(p) for p in sorted(glob.glob("/kaggle/input/**/results", recursive=True))]
    return [d for d in dirs if d.is_dir()]


def standard_splits(df: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
    """The single fixed 70/15/15 split shared by all five models."""
    df = load_unified() if df is None else df
    return {k: df[df.split == k].reset_index(drop=True) for k in ("train", "val", "test")}


def cross_splits(setting: str, df: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
    """Cross-dataset protocol. Train/val come only from the two training sources
    (their standard train/val portions); test is the held-out source's standard test
    portion, so in-domain and out-of-domain scores are measured on identical examples.
    No example of the held-out source is ever used for training, early stopping or
    threshold selection."""
    df = load_unified() if df is None else df
    cfg = CROSS_SETTINGS[setting]
    tr = df[(df.split == "train") & df.source.isin(cfg["train_sources"])]
    va = df[(df.split == "val") & df.source.isin(cfg["train_sources"])]
    te = df[(df.split == "test") & (df.source == cfg["test_source"])]
    return {k: v.reset_index(drop=True) for k, v in (("train", tr), ("val", va), ("test", te))}


# --------------------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------------------
def compute_metrics(y_true, prob, threshold: float = 0.5) -> dict:
    from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                                 roc_auc_score)

    y_true = np.asarray(y_true).astype(int)
    prob = np.asarray(prob, dtype=float)
    pred = (prob >= threshold).astype(int)
    out = {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "macro_f1": float(f1_score(y_true, pred, average="macro", zero_division=0)),
    }
    out["roc_auc"] = float(roc_auc_score(y_true, prob)) if len(set(y_true)) > 1 else float("nan")
    return out


def metrics_by_source(df: pd.DataFrame, prob, threshold: float = 0.5) -> dict:
    prob = np.asarray(prob, dtype=float)
    res = {"overall": compute_metrics(df.label.values, prob, threshold)}
    for src in SOURCES:
        m = (df.source == src).values
        if m.any():
            res[src] = compute_metrics(df.label.values[m], prob[m], threshold)
    return res


def metrics_by_column(df: pd.DataFrame, prob, column: str, threshold: float = 0.5) -> pd.DataFrame:
    prob = np.asarray(prob, dtype=float)
    rows = {}
    for val in sorted(df[column].unique()):
        m = (df[column] == val).values
        rows[val] = compute_metrics(df.label.values[m], prob[m], threshold)
    return pd.DataFrame(rows).T


def save_predictions(model_name: str, section: str, df: pd.DataFrame, prob) -> Path:
    """Persist per-example test probabilities (used for significance tests in the analysis)."""
    d = RESULTS_DIR / "predictions"
    d.mkdir(exist_ok=True)
    out = pd.DataFrame({"pair_id": df.pair_id.values, "source": df.source.values,
                        "pair_type": df.pair_type.values, "overlap_bin": df.overlap_bin.values,
                        "label": df.label.values, "prob": np.asarray(prob, dtype=float)})
    path = d / f"{model_name}_{section}.csv"
    out.to_csv(path, index=False)
    return path


def save_results(model_name: str, results: dict) -> Path:
    path = RESULTS_DIR / f"{model_name}_results.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    return path


def load_results(model_name: str) -> dict:
    for d in find_results_dirs():
        p = d / f"{model_name}_results.json"
        if p.exists():
            with open(p, encoding="utf-8") as f:
                return json.load(f)
    raise FileNotFoundError(f"{model_name}_results.json not found in {find_results_dirs()}")


def run_examples(predict_fn) -> pd.DataFrame:
    """Apply a model's predict function to the four required examples."""
    rows = []
    for s1, s2, exp in EXAMPLES:
        p = float(predict_fn(s1, s2))
        rows.append({
            "sentence1": s1, "sentence2": s2,
            "expected": "Paraphrase" if exp else "Not a Paraphrase",
            "predicted": "Paraphrase" if p >= 0.5 else "Not a Paraphrase",
            "p_paraphrase": round(p, 4),
            "correct": (p >= 0.5) == bool(exp),
        })
    return pd.DataFrame(rows)
