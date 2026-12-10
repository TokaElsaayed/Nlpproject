"""Build the unified QQP + MRPC + PAWS dataset and the single fixed 70/15/15 split.

Pipeline (every step is counted in the returned report):
  1. load every labelled split of the three corpora (QQP test has no labels -> not used)
  2. standardise columns to sentence1 / sentence2 / label (+ source, orig_split)
  3. drop missing / invalid records (null text, empty text, label not in {0, 1},
     degenerate pairs whose two sentences are identical after normalisation)
  4. canonical ordering: (A, B) and (B, A) become the same pair
  5. exact duplicates inside a source: keep one copy; if the copies disagree on the
     label the pair is ambiguous and every copy is dropped
  6. pairs that occur in more than one source are dropped from all sources
  7. leakage groups: union-find over sentences, where two sentences are linked if they
     are equal after normalisation OR have the same bag of words (near-duplicates such
     as re-orderings). Every pair joins the group of its sentences, so a sentence (or a
     near-duplicate of it) never appears in two different splits.
  8. source-aware, group-aware split: inside each source, whole groups are assigned to
     train / val / test until the 70 / 15 / 15 targets are reached. Very large groups
     (QQP hub questions) are put in train so that val/test stay representative.

The procedure is fully deterministic (fixed seed, sorted inputs), so every notebook that
rebuilds it obtains byte-identical splits; `split_fingerprint` lets you verify this.
"""
from __future__ import annotations

import glob
import hashlib
import os
import re

import numpy as np
import pandas as pd

from .common import (PROC_DIR, RAW_DIR, SEED, SOURCES, UNIFIED_PATH, canonical_order, clean_text,
                     normalize_key, tokenize)

# (HF repo, config directory, labelled splits)
HF_SOURCES = {
    "qqp": ("nyu-mll/glue", "qqp", ["train", "validation"]),
    "mrpc": ("nyu-mll/glue", "mrpc", ["train", "validation", "test"]),
    "paws": ("google-research-datasets/paws", "labeled_final", ["train", "validation", "test"]),
}
SPLIT_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
LARGE_GROUP_FRAC = 0.002     # groups bigger than 0.2 % of their source go to train


# ----------------------------------------------------------------------------- raw data
def _download(src: str, split: str, dest) -> None:
    repo, cfg, _ = HF_SOURCES[src]
    try:
        from huggingface_hub import hf_hub_download, list_repo_files

        files = [f for f in list_repo_files(repo, repo_type="dataset")
                 if f.startswith(f"{cfg}/{split}-") and f.endswith(".parquet")]
        if not files:
            raise FileNotFoundError(f"no parquet for {repo}/{cfg}/{split}")
        parts = [pd.read_parquet(hf_hub_download(repo, f, repo_type="dataset")) for f in sorted(files)]
        df = pd.concat(parts, ignore_index=True)
    except Exception as e:                                   # fall back to the datasets library
        print(f"  hf_hub parquet download failed ({e!r}); trying datasets.load_dataset")
        from datasets import load_dataset

        df = load_dataset(repo, cfg, split=split).to_pandas()
    dest.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(dest, index=False)


def fetch_raw(verbose: bool = True) -> dict:
    """Make sure RAW_DIR/<source>/<split>.parquet exists for every labelled split.
    Looks in RAW_DIR, then in attached Kaggle inputs, then downloads from the HF Hub."""
    paths = {}
    for src, (_, _, splits) in HF_SOURCES.items():
        for split in splits:
            dest = RAW_DIR / src / f"{split}.parquet"
            if not dest.exists():
                hits = sorted(glob.glob(f"/kaggle/input/**/{src}/{split}.parquet", recursive=True))
                if hits:
                    dest = type(dest)(hits[0])
                else:
                    if verbose:
                        print(f"  downloading {src}/{split} ...", flush=True)
                    _download(src, split, dest)
            paths[(src, split)] = dest
    return paths


def load_raw(verbose: bool = True) -> pd.DataFrame:
    frames = []
    for (src, split), path in fetch_raw(verbose).items():
        df = pd.read_parquet(path).rename(columns={"question1": "sentence1", "question2": "sentence2"})
        df = df[["sentence1", "sentence2", "label"]].copy()
        df["source"], df["orig_split"] = src, split
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


# ----------------------------------------------------------------------------- helpers
class _UnionFind:
    def __init__(self, n):
        self.p = np.arange(n)

    def find(self, x):
        p = self.p
        root = x
        while p[root] != root:
            root = p[root]
        while p[x] != root:
            p[x], x = root, p[x]
        return root

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def _bag_key(norm: str) -> str:
    return " ".join(sorted(set(norm.split())))


def _pair_type(s1: str, s2: str) -> str:
    q1, q2 = s1.rstrip().endswith("?"), s2.rstrip().endswith("?")
    return "question" if q1 and q2 else ("statement" if not q1 and not q2 else "mixed")


_ALNUM = re.compile(r"[a-z0-9]")


def _jaccard(s1: str, s2: str) -> float:
    a = {t for t in tokenize(s1) if _ALNUM.search(t)}
    b = {t for t in tokenize(s2) if _ALNUM.search(t)}
    return len(a & b) / max(1, len(a | b))


def _assign_splits(df: pd.DataFrame, rng) -> np.ndarray:
    """Per source, and per label stratum (majority label of the group), order the groups as
    [large groups, then shuffled small groups] and cut the cumulative size at 70 % / 85 %."""
    split = np.empty(len(df), dtype=object)
    for src in SOURCES:
        m = (df.source == src).values
        g = df.loc[m].groupby("group").label.agg(["size", "mean"])
        n = int(m.sum())
        g["big"] = g["size"] > max(1, LARGE_GROUP_FRAC * n)
        g["stratum"] = (g["mean"] >= 0.5).astype(int)
        g2s = {}
        for _, gs in g.groupby("stratum"):
            big = np.sort(gs.index[gs.big].values)
            small = rng.permutation(np.sort(gs.index[~gs.big].values))
            order = np.concatenate([big, small])
            cum = np.cumsum(gs.loc[order, "size"].values)
            tot = cum[-1]
            lab = np.where(cum <= SPLIT_RATIOS["train"] * tot, "train",
                           np.where(cum <= (SPLIT_RATIOS["train"] + SPLIT_RATIOS["val"]) * tot, "val", "test"))
            g2s.update(zip(order, lab))
        split[m] = df.loc[m, "group"].map(g2s).values
    return split


def split_fingerprint(df: pd.DataFrame) -> str:
    """Hash of (pair, label, split): identical fingerprints <=> identical splits."""
    h = hashlib.sha256()
    for row in df.sort_values("pair_id")[["pair_id", "label", "split"]].itertuples(index=False):
        h.update(f"{row.pair_id}|{row.label}|{row.split}\n".encode())
    return h.hexdigest()[:16]


# ----------------------------------------------------------------------------- main
def build_unified(save: bool = True, verbose: bool = True) -> tuple[pd.DataFrame, dict]:
    rep: dict = {}
    df = load_raw(verbose)
    rep["raw"] = df.groupby("source").size().to_dict()

    # 3. missing / invalid
    n = len(df)
    df = df.dropna(subset=["sentence1", "sentence2", "label"])
    df["label"] = pd.to_numeric(df["label"], errors="coerce")
    df = df[df.label.isin([0, 1])].copy()
    df["label"] = df.label.astype(int)
    df["sentence1"] = df.sentence1.map(clean_text)
    df["sentence2"] = df.sentence2.map(clean_text)
    k1 = df.sentence1.map(normalize_key)
    k2 = df.sentence2.map(normalize_key)
    valid = (k1 != "") & (k2 != "")
    rep["dropped_missing_or_invalid"] = int(n - valid.sum())
    self_pair = valid & (k1 == k2)
    rep["dropped_identical_sentences"] = int(self_pair.sum())
    df = df[valid & ~self_pair].copy()

    # 4. canonical ordering
    pairs = [canonical_order(a, b) for a, b in zip(df.sentence1.values, df.sentence2.values)]
    df["sentence1"] = [p[0] for p in pairs]
    df["sentence2"] = [p[1] for p in pairs]
    df["key1"] = df.sentence1.map(normalize_key)
    df["key2"] = df.sentence2.map(normalize_key)
    df["pair_key"] = df.key1 + "\t" + df.key2

    # 5. duplicates inside each source
    n = len(df)
    nlab = df.groupby(["source", "pair_key"]).label.transform("nunique")
    rep["dropped_conflicting_label_duplicates"] = int((nlab > 1).sum())
    df = df[nlab == 1]
    df = df.sort_values(["source", "orig_split", "pair_key"]).drop_duplicates(["source", "pair_key"])
    rep["dropped_exact_duplicates"] = int(n - len(df) - rep["dropped_conflicting_label_duplicates"])

    # 6. overlap across sources
    nsrc = df.groupby("pair_key").source.transform("nunique")
    rep["dropped_cross_source_overlap"] = int((nsrc > 1).sum())
    df = df[nsrc == 1].reset_index(drop=True)

    # 7. leakage groups (exact + bag-of-words near duplicates)
    nodes: dict[str, int] = {}
    ids1 = np.array([nodes.setdefault(k, len(nodes)) for k in df.key1.values])
    ids2 = np.array([nodes.setdefault(k, len(nodes)) for k in df.key2.values])
    uf = _UnionFind(len(nodes))
    bag_first: dict[str, int] = {}
    for k, i in nodes.items():
        j = bag_first.setdefault(_bag_key(k), i)
        if j != i:
            uf.union(i, j)
    for a, b in zip(ids1, ids2):
        uf.union(a, b)
    df["group"] = np.array([uf.find(a) for a in ids1])
    gsize = df.groupby("group").size()
    rep["n_groups"] = int(len(gsize))
    rep["largest_group"] = int(gsize.max())

    # extra analysis columns
    df["pair_id"] = [hashlib.md5(k.encode()).hexdigest()[:12] for k in df.pair_key.values]
    df["pair_type"] = [_pair_type(a, b) for a, b in zip(df.sentence1.values, df.sentence2.values)]
    df["jaccard"] = [_jaccard(a, b) for a, b in zip(df.sentence1.values, df.sentence2.values)]
    df["overlap_bin"] = pd.cut(df.jaccard, [-0.01, 0.3, 0.6, 1.01],
                               labels=["low (<0.3)", "mid (0.3-0.6)", "high (>=0.6)"]).astype(str)

    # 8. source-aware, group-aware split
    df = df.sort_values("pair_id").reset_index(drop=True)
    df["split"] = _assign_splits(df, np.random.default_rng(SEED))

    df = df[["pair_id", "sentence1", "sentence2", "label", "source", "orig_split", "split",
             "group", "pair_type", "jaccard", "overlap_bin"]]
    rep["final"] = df.groupby("source").size().to_dict()
    rep["fingerprint"] = split_fingerprint(df)
    if save:
        PROC_DIR.mkdir(parents=True, exist_ok=True)
        df.to_parquet(UNIFIED_PATH, index=False)
    if verbose:
        for k, v in rep.items():
            print(f"  {k}: {v}")
    return df, rep


def leakage_check(df: pd.DataFrame) -> pd.DataFrame:
    """Count sentences / pairs / groups shared between splits (should all be 0)."""
    rows = []
    sent = {s: set(df.loc[df.split == s, "sentence1"].map(normalize_key))
            | set(df.loc[df.split == s, "sentence2"].map(normalize_key)) for s in ("train", "val", "test")}
    grp = {s: set(df.loc[df.split == s, "group"]) for s in ("train", "val", "test")}
    pid = {s: set(df.loc[df.split == s, "pair_id"]) for s in ("train", "val", "test")}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        rows.append({"splits": f"{a} & {b}", "shared_pairs": len(pid[a] & pid[b]),
                     "shared_sentences": len(sent[a] & sent[b]), "shared_groups": len(grp[a] & grp[b])})
    return pd.DataFrame(rows)
