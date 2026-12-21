"""One evaluation protocol for all five models.

Each model notebook builds an *adapter* (how to train / predict / save that model) and hands
it to `Experiment`, which runs exactly the same steps for every model:

  1. load the unified dataset and print the split fingerprint (must be identical everywhere)
  2. STANDARD: train on the shared train split, model selection on val, evaluate ONCE on test
     (overall, per source, per sentence type, per lexical-overlap bin)
  3. the four required example pairs + a symmetry check  f(A, B) == f(B, A)
  4. CROSS-DATASET: three fresh models, each trained on two sources and tested on the third
     source's test portion (which the model never sees - no training, no early stopping,
     no calibration). The standard model's score on the very same examples is stored as the
     in-domain reference, so the generalisation gap is measured on identical data.
  5. results/<model>_results.json + results/predictions/<model>_*.csv

Set the environment variable NLP_SMOKE=1 to run everything on a tiny subsample (pipeline test).
"""
from __future__ import annotations

import gc
import os
import time

import numpy as np
import pandas as pd

from .common import (CROSS_SETTINGS, SEED, SOURCES, compute_metrics, cross_splits, load_unified,
                     metrics_by_column, metrics_by_source, run_examples, save_predictions,
                     save_results, set_seed, standard_splits)
from .prepare import split_fingerprint

SMOKE = os.environ.get("NLP_SMOKE") == "1"


def _smoke_subsample(df: pd.DataFrame, n_train=400, n_eval=120) -> pd.DataFrame:
    parts = [g.sample(min(len(g), n_train if sp == "train" else n_eval), random_state=SEED)
             for (src, sp), g in df.groupby(["source", "split"])]
    return pd.concat(parts).sort_values("pair_id").reset_index(drop=True)


def _free():
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


# ----------------------------------------------------------------------------- adapters
class RecurrentAdapter:
    def __init__(self, cfg, glove=None):
        from .embeddings import load_glove

        self.cfg, self.glove = cfg, glove or load_glove()
        self.history = {}

    def config(self):
        from dataclasses import asdict

        return asdict(self.cfg)

    def fit(self, splits, tag):
        from .recurrent import train_siamese

        model, vocab, hist = train_siamese(splits, self.cfg, glove=self.glove)
        self.history[tag] = hist
        return model, vocab

    def predict(self, m, df):
        from .recurrent import predict_frame

        return predict_frame(m[0], m[1], df)

    def pair_predictor(self, m):
        from .recurrent import make_predictor

        return make_predictor(*m)

    def save(self, m, name):
        from .recurrent import save_siamese

        return save_siamese(m[0], m[1], name)


class HMMAdapter:
    def __init__(self, cfg, glove=None):
        from .embeddings import load_glove

        self.cfg, self.glove = cfg, glove or load_glove()
        self.history = {}

    def config(self):
        from dataclasses import asdict

        return asdict(self.cfg)

    def fit(self, splits, tag):
        from .hmm_model import HMMParaphraseClassifier, PairFeaturizer

        tr = splits["train"]
        feat = PairFeaturizer(*self.glove, np.concatenate([tr.sentence1.values, tr.sentence2.values]))
        print(f"[HMM:{tag}] train={len(tr):,}  val={len(splits['val']):,}")
        return HMMParaphraseClassifier(feat, self.cfg).fit(tr, splits["val"])

    def predict(self, m, df):
        return m.predict_proba(df)

    def pair_predictor(self, m):
        return m.predict_pair

    def save(self, m, name):
        return m.save(name)


class BertAdapter:
    def __init__(self, cfg, cross_epochs: int | None = None):
        self.cfg, self.cross_epochs = cfg, cross_epochs
        self.history = {}

    def config(self):
        from dataclasses import asdict

        return {**asdict(self.cfg), "cross_epochs": self.cross_epochs or self.cfg.epochs}

    def fit(self, splits, tag):
        from dataclasses import replace

        from .bert_model import train_bert

        cfg = self.cfg if tag == "standard" or not self.cross_epochs else replace(self.cfg, epochs=self.cross_epochs)
        model, tok, hist = train_bert(splits, cfg)
        self.history[tag] = hist
        return model, tok

    def predict(self, m, df):
        from .bert_model import predict_frame

        return predict_frame(m[0], m[1], df, self.cfg.max_len)

    def pair_predictor(self, m):
        from .bert_model import make_predictor

        return make_predictor(m[0], m[1], self.cfg.max_len)

    def save(self, m, name):
        from .bert_model import save_bert

        return save_bert(m[0], m[1], self.cfg, name)


# ----------------------------------------------------------------------------- experiment
class Experiment:
    def __init__(self, model_name: str, adapter, df: pd.DataFrame | None = None):
        set_seed(SEED)
        self.name, self.adapter = model_name, adapter
        df = load_unified() if df is None else df
        self.fingerprint = split_fingerprint(df)
        if SMOKE:
            df = _smoke_subsample(df)
            print("SMOKE MODE: tiny subsample, results are NOT meaningful")
        self.df = df
        self.splits = standard_splits(df)
        self.model = None
        self.results = {"model": model_name, "split_fingerprint": self.fingerprint, "smoke": SMOKE,
                        "config": adapter.config(), "threshold": 0.5,
                        "sizes": {k: int(len(v)) for k, v in self.splits.items()},
                        "standard": {}, "breakdown": {}, "cross": {}, "timing_min": {}}
        print(f"[{model_name}] split fingerprint {self.fingerprint}  "
              + "  ".join(f"{k}={len(v):,}" for k, v in self.splits.items()))

    # -- 2. standard
    def train_standard(self):
        t0 = time.time()
        self.model = self.adapter.fit(self.splits, "standard")
        self.results["timing_min"]["standard_train"] = (time.time() - t0) / 60
        self.adapter.save(self.model, f"{self.name}_standard")
        return self.model

    def evaluate_standard(self) -> pd.DataFrame:
        t0 = time.time()
        va, te = self.splits["val"], self.splits["test"]
        pv, pt = self.adapter.predict(self.model, va), self.adapter.predict(self.model, te)
        self.results["timing_min"]["standard_predict_val_test"] = (time.time() - t0) / 60
        self.test_prob = pt
        self.results["standard"] = {"val": metrics_by_source(va, pv), "test": metrics_by_source(te, pt)}
        self.results["breakdown"] = {
            col: metrics_by_column(te, pt, col).to_dict("index")
            for col in ("pair_type", "overlap_bin")}
        self.results["breakdown"]["source_x_overlap"] = {
            f"{s} | {b}": compute_metrics(te.label.values[m], pt[m])
            for (s, b), idx in te.groupby(["source", "overlap_bin"]).groups.items()
            if len(m := te.index.isin(idx)) and m.sum() >= 30}
        save_predictions(self.name, "standard_test", te, pt)
        save_results(self.name, self.results)
        return self.standard_table()

    def standard_table(self) -> pd.DataFrame:
        rows = []
        for split in ("val", "test"):
            for subset, m in self.results["standard"][split].items():
                rows.append({"split": split, "subset": subset, **m})
        return pd.DataFrame(rows).set_index(["split", "subset"]).round(4)

    def breakdown_table(self, key: str) -> pd.DataFrame:
        return pd.DataFrame(self.results["breakdown"][key]).T.round(4)

    # -- 3. examples
    def examples(self) -> pd.DataFrame:
        f = self.adapter.pair_predictor(self.model)
        ex = run_examples(f)
        ex["p_swapped"] = [round(float(f(b, a)), 4) for a, b in zip(ex.sentence1, ex.sentence2)]
        self.results["examples"] = ex.to_dict("records")
        save_results(self.name, self.results)
        return ex

    # -- 4. cross-dataset
    def run_cross(self, settings=None, release_standard: bool = True) -> pd.DataFrame:
        if release_standard:        # the standard model is saved; free memory for the new runs
            self.model = None
            _free()
        te_std = self.splits["test"]
        for setting in settings or CROSS_SETTINGS:
            cfg = CROSS_SETTINGS[setting]
            cs = cross_splits(setting, self.df)
            print(f"\n=== {setting}: train on {' + '.join(cfg['train_sources'])}  "
                  f"->  test on {cfg['test_source']} ({len(cs['test']):,} unseen pairs) ===")
            t0 = time.time()
            m = self.adapter.fit(cs, setting)
            train_min = (time.time() - t0) / 60
            p_val = self.adapter.predict(m, cs["val"])
            p_ood = self.adapter.predict(m, cs["test"])
            ref_mask = (te_std.source == cfg["test_source"]).values
            self.results["cross"][setting] = {
                **cfg,
                "train_minutes": train_min,
                "val_in_domain": compute_metrics(cs["val"].label.values, p_val),
                "test_out_of_domain": compute_metrics(cs["test"].label.values, p_ood),
                "test_in_domain_reference": compute_metrics(te_std.label.values[ref_mask],
                                                            self.test_prob[ref_mask]),
                "examples": run_examples(self.adapter.pair_predictor(m)).to_dict("records"),
            }
            save_predictions(self.name, f"cross_{setting}", cs["test"], p_ood)
            save_results(self.name, self.results)
            del m
            _free()
        return self.cross_table()

    def cross_table(self) -> pd.DataFrame:
        rows = []
        for setting, r in self.results["cross"].items():
            ood, ind = r["test_out_of_domain"], r["test_in_domain_reference"]
            rows.append({"setting": setting, "trained_on": "+".join(r["train_sources"]),
                         "tested_on": r["test_source"], "n_test": ood["n"],
                         "in_domain_acc": ind["accuracy"], "cross_acc": ood["accuracy"],
                         "acc_drop": ind["accuracy"] - ood["accuracy"],
                         "in_domain_f1": ind["f1"], "cross_f1": ood["f1"],
                         "in_domain_auc": ind["roc_auc"], "cross_auc": ood["roc_auc"]})
        return pd.DataFrame(rows).set_index("setting").round(4)

    # -- 5. export
    def out_dir(self, kind: str):
        """results/<model>/<kind>/ (kind = figures | tables)."""
        from .common import RESULTS_DIR

        d = RESULTS_DIR / self.name / kind
        d.mkdir(parents=True, exist_ok=True)
        return d

    def save_fig(self, fig, name: str):
        path = self.out_dir("figures") / f"{name}.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        return path

    def save_table(self, df: pd.DataFrame, name: str):
        path = self.out_dir("tables") / f"{name}.csv"
        df.to_csv(path)
        return path

    def save_all_tables(self):
        if self.results["standard"]:
            self.save_table(self.standard_table(), "standard_metrics")
            for key in self.results["breakdown"]:
                self.save_table(self.breakdown_table(key), f"breakdown_{key}")
        if self.results.get("examples"):
            self.save_table(pd.DataFrame(self.results["examples"]), "examples")
        if self.results["cross"]:
            self.save_table(self.cross_table(), "cross_dataset")
        for tag, h in self.adapter.history.items():
            if h:
                self.save_table(pd.DataFrame(h), f"history_{tag}")

    def finish(self):
        """Save results JSON + tables and zip everything into /kaggle/working/<model>_results.zip.
        Zip layout (unzip inside the local results/ folder):
            <model>_results.json, predictions/<model>_*.csv, <model>/figures/*.png, <model>/tables/*.csv"""

        from .common import PROJECT_ROOT, RESULTS_DIR

        self.results["history"] = self.adapter.history
        path = save_results(self.name, self.results)
        self.save_all_tables()
        files = [path.name] + [f"predictions/{p.name}" for p in sorted((RESULTS_DIR / "predictions").glob(f"{self.name}_*.csv"))]
        files += [str(p.relative_to(RESULTS_DIR)).replace("\\", "/") for p in sorted((RESULTS_DIR / self.name).rglob("*")) if p.is_file()]
        zip_path = _zip(PROJECT_ROOT / f"{self.name}_results.zip", RESULTS_DIR, files)
        print(f"saved {path}\nzip   {zip_path}  ({len(files)} files)")
        return zip_path


    def export_model(self):
        """Zip the trained standard model into /kaggle/working/<model>_model.zip.
        Zip layout (unzip inside D:/nlpproject_data/models/ for the local demo): <model>_standard/..."""
        from .common import MODEL_DIR, PROJECT_ROOT

        d = MODEL_DIR / f"{self.name}_standard"
        files = [str(p.relative_to(MODEL_DIR)).replace("\\", "/") for p in sorted(d.rglob("*")) if p.is_file()]
        zip_path = _zip(PROJECT_ROOT / f"{self.name}_model.zip", MODEL_DIR, files)
        print(f"zip   {zip_path}  ({len(files)} files: {', '.join(f.split('/', 1)[1] for f in files)})")
        return zip_path


def _zip(zip_path, root, rel_files):
    import zipfile

    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for f in rel_files:
            z.write(root / f, arcname=f)
    return zip_path


# ----------------------------------------------------------------------------- plots
def plot_history(history: dict, metric: str = "val_accuracy", ax=None, title=None):
    import matplotlib.pyplot as plt

    ax = ax or plt.gca()
    for tag, h in history.items():
        if not h:
            continue
        h = pd.DataFrame(h)
        x = h["step"] if "step" in h else h["epoch"]
        ax.plot(x, h[metric], marker="o", label=tag)
    ax.set_xlabel("optimizer step" if any("step" in (h[0] if h else {}) for h in history.values()) else "epoch")
    ax.set_ylabel(metric)
    ax.set_title(title or metric)
    ax.legend()
    ax.grid(alpha=0.3)
    return ax


def plot_confusion(df: pd.DataFrame, prob, title: str = "test", ax=None):
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay

    ax = ax or plt.gca()
    ConfusionMatrixDisplay.from_predictions(df.label.values, (np.asarray(prob) >= 0.5).astype(int),
                                            display_labels=["not para", "para"], ax=ax,
                                            colorbar=False, normalize="true", values_format=".2f")
    ax.set_title(title)
    return ax
