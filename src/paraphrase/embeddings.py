"""GloVe (6B, 300d, lower-cased) word vectors and a vocabulary built per training run."""
from __future__ import annotations

import json
from collections import Counter

import numpy as np

from .common import EMB_DIR, SEED

GLOVE_REPO = "sentence-transformers/average_word_embeddings_glove.6B.300d"
_CACHE = EMB_DIR / "glove.6B.300d"


def load_glove() -> tuple[dict[str, int], np.ndarray]:
    """Return (word -> row index, matrix[400k, 300]). Rows are ordered by corpus frequency."""
    words_path, mat_path = _CACHE.with_suffix(".words.json"), _CACHE.with_suffix(".npy")
    if not mat_path.exists():
        from safetensors.numpy import load_file

        local = EMB_DIR / "glove_src"
        cfg, wts = local / "whitespacetokenizer_config.json", local / "model.safetensors"
        if not wts.exists():
            from huggingface_hub import hf_hub_download

            cfg = hf_hub_download(GLOVE_REPO, "0_WordEmbeddings/whitespacetokenizer_config.json",
                                  cache_dir=EMB_DIR / "hub")
            wts = hf_hub_download(GLOVE_REPO, "0_WordEmbeddings/model.safetensors",
                                  cache_dir=EMB_DIR / "hub")
        with open(cfg, encoding="utf-8") as f:
            vocab = json.load(f)["vocab"]
        mat = next(iter(load_file(wts).values())).astype(np.float32)
        assert mat.shape[0] == len(vocab), (mat.shape, len(vocab))
        np.save(mat_path, mat)
        with open(words_path, "w", encoding="utf-8") as f:
            json.dump(vocab, f)
    with open(words_path, encoding="utf-8") as f:
        vocab = json.load(f)
    mat = np.load(mat_path, mmap_mode="r")
    return {w: i for i, w in enumerate(vocab) if w}, mat


class Vocab:
    PAD, UNK = 0, 1

    def __init__(self, itos: list[str]):
        self.itos = itos
        self.stoi = {w: i for i, w in enumerate(itos)}

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, tokens: list[str], max_len: int) -> list[int]:
        ids = [self.stoi.get(t, self.UNK) for t in tokens[:max_len]]
        return ids or [self.UNK]

    @classmethod
    def build(cls, token_lists, glove_index: dict[str, int], max_glove: int = 100_000,
              min_freq: int = 2) -> "Vocab":
        """Top-`max_glove` GloVe words (so unseen-but-common words at prediction time still
        get a meaningful vector) plus training tokens seen at least `min_freq` times."""
        glove_top = sorted(glove_index, key=glove_index.get)[:max_glove]
        counts = Counter(t for toks in token_lists for t in toks)
        extra = sorted(t for t, c in counts.items() if c >= min_freq and t not in glove_index)
        return cls(["<pad>", "<unk>"] + glove_top + extra)

    def embedding_matrix(self, glove_index, glove_mat, dim: int = 300) -> tuple[np.ndarray, float]:
        rng = np.random.default_rng(SEED)
        emb = rng.normal(0.0, 0.3, size=(len(self), dim)).astype(np.float32)
        emb[self.PAD] = 0.0
        hit = 0
        for i, w in enumerate(self.itos[2:], start=2):
            j = glove_index.get(w)
            if j is not None:
                emb[i] = glove_mat[j]
                hit += 1
        return emb, hit / max(1, len(self) - 2)

    def to_json(self) -> list[str]:
        return self.itos
