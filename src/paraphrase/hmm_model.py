"""HMM paraphrase classifier (generative, class-conditional Gaussian HMMs).

A sentence pair (A, B) is turned into an observation sequence by walking over the words
of A and then the words of B. For every word w we emit a 4-d observation describing how
well it is "covered" by the other sentence:

    1. max cosine similarity (GloVe) between w and any word of the other sentence
       (exact string match counts as 1.0)
    2. exact-match indicator
    3. relative-position distortion |pos(w)/len - pos(best match)/len_other|
       (captures re-ordering, which matters for PAWS word-swap pairs)
    4. normalised IDF of w (content words weigh more than function words)

Two Gaussian HMMs are trained with Baum-Welch: one on paraphrase sequences, one on
non-paraphrase sequences. The score of a pair is the per-token log-likelihood ratio
    s = [log P(x | HMM_para) - log P(x | HMM_non)] / T
which is mapped to a probability with Platt scaling fitted on the VALIDATION split only.
"""
from __future__ import annotations

import math
import time
from collections import Counter
from dataclasses import dataclass

import joblib
import numpy as np
from hmmlearn.hmm import GaussianHMM
from sklearn.linear_model import LogisticRegression

from .common import MODEL_DIR, SEED, canonical_order, clean_text, compute_metrics, tokenize

FEATURE_NAMES = ["max_sim", "exact_match", "distortion", "idf"]


@dataclass
class HMMConfig:
    n_states: int = 5
    n_iter: int = 30
    tol: float = 1e-2
    min_covar: float = 1e-2
    # Baum-Welch costs ~0.3 ms per sequence per iteration on CPU; 50k pairs per class keeps
    # one fit at ~10 min. None = use every training pair.
    max_train_pairs_per_class: int | None = 50_000


def _words(s: str) -> list[str]:
    return [t for t in tokenize(s) if t[0].isalnum() or t == "n't"]


class PairFeaturizer:
    def __init__(self, glove_index, glove_mat, train_texts):
        self.glove_index, self.glove_mat = glove_index, glove_mat
        df = Counter()
        n = 0
        for s in train_texts:
            df.update(set(_words(s)))
            n += 1
        self.idf = {w: math.log((1 + n) / (1 + c)) + 1 for w, c in df.items()}
        self.max_idf = math.log(1 + n) + 1
        self._cache: dict[str, np.ndarray] = {}

    def _vec(self, w):
        v = self._cache.get(w)
        if v is None:
            j = self.glove_index.get(w)
            if j is None:
                v = np.zeros(self.glove_mat.shape[1], dtype=np.float32)
            else:
                v = np.asarray(self.glove_mat[j], dtype=np.float32)
                v = v / (np.linalg.norm(v) + 1e-8)
            self._cache[w] = v
        return v

    def _side(self, a, b, S):
        la, lb = len(a), len(b)
        j = S.argmax(1)
        best = S[np.arange(la), j]
        exact = np.array([w in set(b) for w in a], dtype=np.float32)
        pa = np.arange(la) / max(1, la - 1)
        pb = j / max(1, lb - 1)
        idf = np.array([self.idf.get(w, self.max_idf) / self.max_idf for w in a], dtype=np.float32)
        return np.stack([best, exact, np.abs(pa - pb), idf], axis=1)

    def sequence(self, s1: str, s2: str) -> np.ndarray:
        a, b = _words(s1) or ["<empty>"], _words(s2) or ["<empty>"]
        A = np.stack([self._vec(w) for w in a])
        B = np.stack([self._vec(w) for w in b])
        S = A @ B.T
        S = np.maximum(S, (np.array(a)[:, None] == np.array(b)[None, :]).astype(np.float32))
        return np.concatenate([self._side(a, b, S), self._side(b, a, S.T)]).astype(np.float64)

    def sequences(self, df):
        return [self.sequence(x, y) for x, y in zip(df.sentence1.values, df.sentence2.values)]


def _fit_hmm(seqs, cfg: HMMConfig, seed: int):
    X = np.concatenate(seqs)
    lengths = [len(s) for s in seqs]
    hmm = GaussianHMM(n_components=cfg.n_states, covariance_type="diag", n_iter=cfg.n_iter,
                      tol=cfg.tol, min_covar=cfg.min_covar, random_state=seed)
    hmm.fit(X, lengths)
    return hmm


def _scores(hmm_pos, hmm_neg, seqs):
    out = np.empty(len(seqs))
    for i, s in enumerate(seqs):
        out[i] = (hmm_pos.score(s) - hmm_neg.score(s)) / len(s)
    return out


class HMMParaphraseClassifier:
    def __init__(self, featurizer: PairFeaturizer, cfg: HMMConfig):
        self.feat, self.cfg = featurizer, cfg
        self.hmm_pos = self.hmm_neg = self.platt = None

    def fit(self, train_df, val_df, verbose=True):
        t0 = time.time()
        seqs = self.feat.sequences(train_df)
        y = train_df.label.values
        rng = np.random.default_rng(SEED)
        pos = [seqs[i] for i in np.flatnonzero(y == 1)]
        neg = [seqs[i] for i in np.flatnonzero(y == 0)]
        k = self.cfg.max_train_pairs_per_class
        if k:
            pos = [pos[i] for i in rng.permutation(len(pos))[:k]]
            neg = [neg[i] for i in rng.permutation(len(neg))[:k]]
        if verbose:
            print(f"  featurised {len(seqs):,} training pairs in {time.time() - t0:.0f}s; "
                  f"fitting HMMs on {len(pos):,} paraphrase / {len(neg):,} non-paraphrase sequences")
        t1 = time.time()
        # the two class-conditional HMMs are independent -> fit them in parallel processes
        self.hmm_pos, self.hmm_neg = joblib.Parallel(n_jobs=2)(
            joblib.delayed(_fit_hmm)(s, self.cfg, seed) for s, seed in ((pos, SEED), (neg, SEED + 1)))
        if verbose:
            print(f"  Baum-Welch done in {time.time() - t1:.0f}s "
                  f"(para converged={self.hmm_pos.monitor_.converged}, iters={self.hmm_pos.monitor_.iter}; "
                  f"non-para converged={self.hmm_neg.monitor_.converged}, iters={self.hmm_neg.monitor_.iter})")
        # Platt scaling on the validation split (never the test split)
        vs = _scores(self.hmm_pos, self.hmm_neg, self.feat.sequences(val_df)).reshape(-1, 1)
        self.platt = LogisticRegression().fit(vs, val_df.label.values)
        vm = compute_metrics(val_df.label.values, self.platt.predict_proba(vs)[:, 1])
        if verbose:
            print(f"  val acc {vm['accuracy']:.4f}  val F1 {vm['f1']:.4f}  val AUC {vm['roc_auc']:.4f}")
        return self

    def raw_scores(self, df):
        return _scores(self.hmm_pos, self.hmm_neg, self.feat.sequences(df))

    def predict_proba(self, df):
        return self.platt.predict_proba(self.raw_scores(df).reshape(-1, 1))[:, 1]

    def predict_pair(self, s1: str, s2: str) -> float:
        """P(paraphrase) for ANY two pieces of text."""
        a, b = canonical_order(clean_text(s1), clean_text(s2))
        s = _scores(self.hmm_pos, self.hmm_neg, [self.feat.sequence(a, b)]).reshape(-1, 1)
        return float(self.platt.predict_proba(s)[0, 1])

    # persistence (GloVe matrix is not pickled; it is re-attached on load)
    def save(self, name: str):
        d = MODEL_DIR / name
        d.mkdir(parents=True, exist_ok=True)
        joblib.dump({"cfg": self.cfg, "hmm_pos": self.hmm_pos, "hmm_neg": self.hmm_neg,
                     "platt": self.platt, "idf": self.feat.idf, "max_idf": self.feat.max_idf},
                    d / "hmm.joblib")
        return d

    @classmethod
    def load(cls, name: str, glove=None):
        from .embeddings import load_glove

        from .common import find_model_dir

        blob = joblib.load(find_model_dir(name) / "hmm.joblib")
        gi, gm = glove or load_glove()
        feat = PairFeaturizer(gi, gm, [])
        feat.idf, feat.max_idf = blob["idf"], blob["max_idf"]
        obj = cls(feat, blob["cfg"])
        obj.hmm_pos, obj.hmm_neg, obj.platt = blob["hmm_pos"], blob["hmm_neg"], blob["platt"]
        return obj
