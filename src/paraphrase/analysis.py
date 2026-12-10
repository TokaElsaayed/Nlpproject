"""Comparison of the five models from their saved results / predictions (no retraining).

Every number in the generated findings is read from results/<model>_results.json or the
per-example prediction files; nothing is hard-coded.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .common import CROSS_SETTINGS, SOURCE_TYPE, SOURCES, find_results_dirs, load_results
from .predictors import MODEL_NAMES

PRETTY = {"rnn": "RNN", "lstm": "LSTM", "gru": "GRU", "hmm": "HMM", "bert": "BERT"}


def load_all(models=MODEL_NAMES) -> dict:
    res = {}
    for m in models:
        try:
            res[m] = load_results(m)
        except FileNotFoundError as e:
            print(f"WARNING: {e}")
    fps = {m: r["split_fingerprint"] for m, r in res.items()}
    smoke = [m for m, r in res.items() if r.get("smoke")]
    print("split fingerprints:", fps)
    if len(set(fps.values())) > 1:
        print("WARNING: models were NOT trained on identical splits!")
    else:
        print("OK: all models used exactly the same splits")
    if smoke:
        print(f"WARNING: {smoke} ran in SMOKE mode - their numbers are not meaningful")
    return res


def load_predictions(model: str, section: str) -> pd.DataFrame | None:
    for d in find_results_dirs():
        p = d / "predictions" / f"{model}_{section}.csv"
        if p.exists():
            return pd.read_csv(p)
    return None


# ----------------------------------------------------------------------------- tables
def majority_baseline(df_test: pd.DataFrame) -> dict:
    out = {"overall": max(df_test.label.mean(), 1 - df_test.label.mean())}
    for s in SOURCES:
        y = df_test.label[df_test.source == s]
        out[s] = max(y.mean(), 1 - y.mean())
    return out


def standard_table(res: dict, metric: str = "accuracy") -> pd.DataFrame:
    rows = {}
    for m, r in res.items():
        t = r["standard"]["test"]
        row = {"overall": t["overall"][metric]}
        row.update({SOURCE_TYPE[s]: t[s][metric] for s in SOURCES if s in t})
        rows[PRETTY[m]] = row
    return pd.DataFrame(rows).T


def overall_table(res: dict) -> pd.DataFrame:
    rows = {}
    for m, r in res.items():
        o = r["standard"]["test"]["overall"]
        rows[PRETTY[m]] = {"accuracy": o["accuracy"], "precision": o["precision"], "recall": o["recall"],
                           "f1": o["f1"], "macro_f1": o["macro_f1"], "roc_auc": o["roc_auc"],
                           "val_accuracy": r["standard"]["val"]["overall"]["accuracy"],
                           "train_min": r["timing_min"].get("standard_train", np.nan)}
    return pd.DataFrame(rows).T


def breakdown_table(res: dict, key: str, metric: str = "accuracy") -> pd.DataFrame:
    return pd.DataFrame({PRETTY[m]: {k: v[metric] for k, v in r["breakdown"][key].items()}
                         for m, r in res.items()}).T


def consistency_table(res: dict) -> pd.DataFrame:
    acc = standard_table(res)[[SOURCE_TYPE[s] for s in SOURCES]]
    return pd.DataFrame({"min_source_acc": acc.min(1), "max_source_acc": acc.max(1),
                         "range": acc.max(1) - acc.min(1), "std": acc.std(1)})


def cross_table(res: dict) -> pd.DataFrame:
    rows = []
    for m, r in res.items():
        for setting, c in r.get("cross", {}).items():
            rows.append({"model": PRETTY[m], "held_out": c["test_source"],
                         "trained_on": "+".join(c["train_sources"]),
                         "in_domain_acc": c["test_in_domain_reference"]["accuracy"],
                         "cross_acc": c["test_out_of_domain"]["accuracy"],
                         "acc_drop": c["test_in_domain_reference"]["accuracy"] - c["test_out_of_domain"]["accuracy"],
                         "in_domain_auc": c["test_in_domain_reference"]["roc_auc"],
                         "cross_auc": c["test_out_of_domain"]["roc_auc"],
                         "cross_f1": c["test_out_of_domain"]["f1"]})
    return pd.DataFrame(rows)


def cross_summary(res: dict) -> pd.DataFrame:
    ct = cross_table(res)
    if ct.empty:
        return ct
    piv = ct.pivot(index="model", columns="held_out", values="cross_acc")
    piv.columns = [f"cross_acc[{c}]" for c in piv.columns]
    piv["mean_cross_acc"] = ct.groupby("model").cross_acc.mean()
    piv["mean_cross_auc"] = ct.groupby("model").cross_auc.mean()
    piv["mean_acc_drop"] = ct.groupby("model").acc_drop.mean()
    return piv.sort_values("mean_cross_acc", ascending=False)


def examples_table(res: dict) -> pd.DataFrame:
    rows = {}
    for m, r in res.items():
        for i, e in enumerate(r.get("examples", []), 1):
            rows.setdefault(f"ex{i}: expected {e['expected']}", {})[PRETTY[m]] = \
                f"{e['predicted']} ({e['p_paraphrase']:.2f}){'' if e['correct'] else '  x'}"
    return pd.DataFrame(rows).T


# ----------------------------------------------------------------------------- statistics
def bootstrap_ci(y, p, n_boot: int = 1000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    correct = ((np.asarray(p) >= 0.5).astype(int) == np.asarray(y)).astype(float)
    idx = rng.integers(0, len(correct), size=(n_boot, len(correct)))
    accs = correct[idx].mean(1)
    return float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5))


def mcnemar(y, p_a, p_b) -> dict:
    """Exact-binomial / chi2 McNemar test on paired test predictions."""
    from scipy.stats import binomtest, chi2

    y = np.asarray(y)
    ca = (np.asarray(p_a) >= 0.5).astype(int) == y
    cb = (np.asarray(p_b) >= 0.5).astype(int) == y
    b, c = int((ca & ~cb).sum()), int((~ca & cb).sum())
    if b + c == 0:
        pval = 1.0
    elif b + c < 50:
        pval = binomtest(b, b + c, 0.5).pvalue
    else:
        pval = float(chi2.sf((abs(b - c) - 1) ** 2 / (b + c), 1))
    return {"a_right_b_wrong": b, "a_wrong_b_right": c, "p_value": pval}


def significance_table(res: dict) -> pd.DataFrame:
    preds = {m: load_predictions(m, "standard_test") for m in res}
    preds = {m: p for m, p in preds.items() if p is not None}
    if not preds:
        return pd.DataFrame()
    best = max(preds, key=lambda m: res[m]["standard"]["test"]["overall"]["accuracy"])
    rows = []
    for m, p in preds.items():
        lo, hi = bootstrap_ci(p.label, p.prob)
        row = {"model": PRETTY[m], "accuracy": res[m]["standard"]["test"]["overall"]["accuracy"],
               "ci95_low": lo, "ci95_high": hi}
        if m != best and len(p) == len(preds[best]) and (p.pair_id.values == preds[best].pair_id.values).all():
            row.update({f"mcnemar_vs_{PRETTY[best]}_p": mcnemar(p.label, preds[best].prob, p.prob)["p_value"]})
        rows.append(row)
    return pd.DataFrame(rows).set_index("model").sort_values("accuracy", ascending=False)


# ----------------------------------------------------------------------------- findings
def findings(res: dict) -> str:
    """Markdown summary whose every statement is derived from the saved results."""
    L = []
    ov = overall_table(res)
    st = standard_table(res)
    cons = consistency_table(res)
    best = ov.accuracy.idxmax()
    worst = ov.accuracy.idxmin()
    L.append("### Standard test set (same 70/15/15 split for every model)")
    L.append(f"- Ranking by test accuracy: " + " > ".join(
        f"**{m}** ({a:.3f})" for m, a in ov.accuracy.sort_values(ascending=False).items()) + ".")
    L.append(f"- {best} is best overall; the gap to {worst} is {ov.accuracy[best] - ov.accuracy[worst]:.3f} "
             f"accuracy and {ov.roc_auc[best] - ov.roc_auc[worst]:.3f} ROC-AUC.")
    for s in SOURCES:
        col = SOURCE_TYPE[s]
        if col in st:
            L.append(f"- {col}: best {st[col].idxmax()} ({st[col].max():.3f}), "
                     f"worst {st[col].idxmin()} ({st[col].min():.3f}).")
    L.append("\n### Consistency across sentence types")
    mc = cons["range"].idxmin()
    L.append(f"- Smallest spread between its best and worst source: **{mc}** "
             f"(range {cons.loc[mc, 'range']:.3f}); largest: {cons['range'].idxmax()} "
             f"(range {cons['range'].max():.3f}).")
    hardest = {m: st.loc[m, [SOURCE_TYPE[s] for s in SOURCES if SOURCE_TYPE[s] in st]].idxmin() for m in st.index}
    L.append("- Hardest source per model: " + ", ".join(f"{m}: {h}" for m, h in hardest.items()) + ".")
    try:
        ob = breakdown_table(res, "overlap_bin")
        if "high (>=0.6)" in ob and "low (<0.3)" in ob:
            L.append("- Accuracy on high-lexical-overlap pairs (where word overlap is NOT a reliable cue, "
                     "e.g. PAWS) vs low-overlap pairs: " + ", ".join(
                         f"{m}: {ob.loc[m, 'high (>=0.6)']:.3f} vs {ob.loc[m, 'low (<0.3)']:.3f}" for m in ob.index) + ".")
    except KeyError:
        pass
    cs = cross_summary(res)
    if not cs.empty:
        L.append("\n### Cross-dataset generalisation (held-out source never seen in training/validation)")
        L.append("- Mean accuracy over the three held-out settings: " + " > ".join(
            f"**{m}** ({a:.3f})" for m, a in cs.mean_cross_acc.items()) + ".")
        g = cs.mean_acc_drop.idxmin()
        L.append(f"- Smallest average drop from in-domain to cross-domain accuracy: **{g}** "
                 f"({cs.mean_acc_drop.min():.3f}); largest: {cs.mean_acc_drop.idxmax()} ({cs.mean_acc_drop.max():.3f}).")
        ct = cross_table(res)
        for s in SOURCES:
            sub = ct[ct.held_out == s]
            if len(sub):
                b = sub.loc[sub.cross_acc.idxmax()]
                L.append(f"- Held-out {SOURCE_TYPE[s]}: best {b.model} ({b.cross_acc:.3f}, AUC {b.cross_auc:.3f}); "
                         f"mean drop over models {sub.acc_drop.mean():.3f}.")
        L.append(f"- **Best generaliser (mean cross-dataset accuracy): {cs.mean_cross_acc.idxmax()}.**")
    ex = {PRETTY[m]: sum(e["correct"] for e in r.get("examples", [])) for m, r in res.items()}
    L.append("\n### The four required example pairs")
    L.append("- Correct out of 4: " + ", ".join(f"{m}: {n}" for m, n in ex.items()) + ".")
    return "\n".join(L)


# ----------------------------------------------------------------------------- export
def out_dir(kind: str):
    """results/comparison/<kind>/ (kind = figures | tables)."""
    from .common import RESULTS_DIR

    d = RESULTS_DIR / "comparison" / kind
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_fig(fig, name: str):
    path = out_dir("figures") / f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    return path


def export_comparison(res: dict):
    """Write every comparison table (CSV) + findings.md and zip results/comparison/ into
    /kaggle/working/comparison_results.zip (unzip inside the local results/ folder)."""
    import zipfile

    from .common import PROJECT_ROOT, RESULTS_DIR

    tables = {"overall": overall_table(res), "accuracy_by_source": standard_table(res),
              "f1_by_source": standard_table(res, "f1"), "consistency": consistency_table(res),
              "significance": significance_table(res), "cross_dataset": cross_table(res),
              "cross_dataset_summary": cross_summary(res), "examples": examples_table(res)}
    for key in ("pair_type", "overlap_bin", "source_x_overlap"):
        try:
            tables[f"accuracy_by_{key}"] = breakdown_table(res, key)
        except KeyError:
            pass
    td = out_dir("tables")
    for name, t in tables.items():
        if t is not None and not t.empty:
            t.to_csv(td / f"{name}.csv", index=name not in ("cross_dataset",))
    root = RESULTS_DIR / "comparison"
    (root / "findings.md").write_text(findings(res), encoding="utf-8")
    zip_path = PROJECT_ROOT / "comparison_results.zip"
    files = [p for p in sorted(root.rglob("*")) if p.is_file()]
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            z.write(p, arcname=str(p.relative_to(RESULTS_DIR)).replace("\\", "/"))
    print(f"zip {zip_path}  ({len(files)} files)")
    return zip_path
