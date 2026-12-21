"""Generate the Kaggle notebooks in ../notebooks.

    python kaggle/build_notebooks.py --repo https://github.com/<user>/<repo>.git [--branch main]

The notebooks contain only the experiment steps. Their first cell clones this repository
(or pulls it if already cloned) and imports the shared code from src/paraphrase, so the model
code lives in exactly one place. After changing src/, just push: every notebook picks up the
new code on its next run. Re-run this script only to change the notebooks themselves.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks"
REPO_URL = "https://github.com/TokaElsaayed/Nlpproject.git"
BRANCH = "main"

md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell


def setup_cells(title: str, intro: str, kaggle: str, pip: str = "", demo_switch: bool = False) -> list:
    lines = [
        "import os, sys, subprocess, warnings",
        "warnings.filterwarnings('ignore')",
        f"REPO_URL = '{REPO_URL}'   # <- your repository",
        f"BRANCH = '{BRANCH}'",
        "# os.environ['NLP_SMOKE'] = '1'   # <- uncomment for a few-minute pipeline test on a tiny subsample",
    ] + ([
        "DEMO_ONLY = False   # <- True: train ONLY the standard model and download it as <model>_model.zip",
        "                    #    (for the demo GUI; skips the 3 cross-dataset models, ~1/3 of the time)",
    ] if demo_switch else []) + [
        "ON_KAGGLE = os.path.exists('/kaggle/working')",
        "if ON_KAGGLE:",
        "    REPO_DIR = '/tmp/nlpproject'   # outside /kaggle/working -> not part of the saved output",
        "    url = REPO_URL",
        "    try:   # private repo: Kaggle secret GITHUB_TOKEN (Add-ons -> Secrets)",
        "        from kaggle_secrets import UserSecretsClient",
        "        url = url.replace('https://', 'https://' + UserSecretsClient().get_secret('GITHUB_TOKEN') + '@')",
        "    except Exception:",
        "        pass   # public repo: no token needed",
        "    import socket",
        "    try:",
        "        socket.create_connection(('github.com', 443), timeout=10).close()",
        "    except OSError:",
        "        raise RuntimeError('No internet in this Kaggle session. Open the right-hand panel -> Session options -> '",
        "                           'turn Internet ON (needs a phone-verified account), then run this cell again.') from None",
        "    import shutil   # always a fresh copy of the latest commit",
        "    shutil.rmtree(REPO_DIR, ignore_errors=True)",
        "    subprocess.run(['git', 'clone', '--depth', '1', '-b', BRANCH, url, REPO_DIR], check=True)",
        "    print(subprocess.run(['git', '-C', REPO_DIR, 'log', '-1', '--format=commit %h  %s  (%ci)'],",
        "                         capture_output=True, text=True).stdout)",
    ]
    if pip:
        pkgs = ", ".join(repr(x) for x in pip.split())
        lines.append(f"    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', {pkgs}], check=True)")
    lines += [
        "else:   # local run: notebooks/ sits next to src/",
        "    REPO_DIR = os.environ.get('NLP_REPO_DIR', os.path.abspath('..'))",
        "CODE_DIR = os.path.join(REPO_DIR, 'src')",
        "for _m in [m for m in sys.modules if m == 'paraphrase' or m.startswith('paraphrase.')]:",
        "    del sys.modules[_m]   # forget code imported before this cell ran (old versions)",
        "if not os.path.isdir(os.path.join(CODE_DIR, 'paraphrase')):",
        "    raise RuntimeError(f'{CODE_DIR}/paraphrase not found - the clone did not work, run this cell again')",
        "import importlib",
        "sys.path_importer_cache.pop(CODE_DIR, None)   # the folder was re-created: drop Python's cached view of it",
        "importlib.invalidate_caches()",
        "if CODE_DIR not in sys.path:",
        "    sys.path.insert(0, CODE_DIR)",
        "from paraphrase import common",
        "print('code    ->', CODE_DIR, '| smoke mode:', os.environ.get('NLP_SMOKE') == '1')",
        "print('results ->', common.RESULTS_DIR)",
        "print('models  ->', common.MODEL_DIR)",
        "try:",
        "    import torch",
        "    print('torch', torch.__version__, '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')",
        "except ImportError:",
        "    pass",
    ]
    return [
        md(f"# {title}\n\n{intro}\n\n**Kaggle settings:** {kaggle}"),
        md("## Setup: get the project code from GitHub\n"
           "Clones the repository (or pulls the latest commit) and imports `src/paraphrase`. "
           "Set `REPO_URL` below to your repository. For a **private** repo, add a Kaggle secret named "
           "`GITHUB_TOKEN` (*Add-ons -> Secrets*) holding a GitHub personal access token with read access."),
        code("\n".join(lines)),
    ]


def save(name: str, cells: list):
    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}}
    OUT.mkdir(exist_ok=True)
    nbf.write(nb, OUT / name)
    print("wrote", OUT / name)


GPU = "Accelerator **GPU T4 x2** (or T4 x1), Internet **ON** (downloads the datasets / GloVe / BERT from the Hugging Face Hub)."
CPU = "Accelerator **None** (CPU is enough), Internet **ON**."
DATA_TIP = ("Optional: attach the output of `01_data_preparation` (*Add Input -> Notebooks*) to skip the "
            "~3-minute dataset build. Without it the notebook rebuilds the identical dataset itself - "
            "the printed **split fingerprint** must match in every notebook.")


# ----------------------------------------------------------------------------- 01 data
def nb_data():
    c = setup_cells(
        "01 - Data preparation: unified QQP + MRPC + PAWS dataset",
        "Builds the single dataset and the single 70/15/15 split used by all five models "
        "(RNN, LSTM, GRU, HMM, BERT). Its output (`artifacts/processed/unified.parquet`) can be attached "
        "to the model notebooks, which otherwise rebuild it deterministically.", CPU)
    c += [
        md("## 1. Build the unified dataset\n"
           "Steps: standardise columns -> drop missing/invalid -> canonical pair order ((A,B)==(B,A)) -> "
           "drop exact duplicates (and duplicates with conflicting labels) -> drop pairs shared across sources -> "
           "leakage groups (union-find over identical / bag-of-words-identical sentences) -> "
           "source-aware, label-stratified, group-aware 70/15/15 split."),
        code("import pandas as pd, numpy as np, matplotlib.pyplot as plt\n"
             "from paraphrase.prepare import build_unified, leakage_check\n"
             "from paraphrase.common import SOURCE_TYPE, CROSS_SETTINGS, cross_splits, UNIFIED_PATH\n"
             "df, report = build_unified(save=True)\n"
             "print('saved', UNIFIED_PATH, df.shape)"),
        code("steps = pd.Series({k: v for k, v in report.items() if k.startswith('dropped')}, name='rows removed')\n"
             "display(steps.to_frame())\n"
             "display(pd.DataFrame({'raw': report['raw'], 'final': report['final']}).assign(kept=lambda t: (t.final / t.raw).round(3)))\n"
             "print('split fingerprint:', report['fingerprint'], '| groups:', report['n_groups'], '| largest group:', report['largest_group'])"),
        md("## 2. Class balance within each dataset and split"),
        code("bal = df.groupby(['source', 'split']).label.agg(n='size', paraphrase_rate='mean').unstack('split')\n"
             "display(bal.round(3))\n"
             "display(pd.crosstab(df.source, df.split, margins=True))\n"
             "fig, ax = plt.subplots(1, 2, figsize=(12, 4))\n"
             "pd.crosstab(df.source, df.label).plot.bar(ax=ax[0], title='label counts per source (log)', logy=True)\n"
             "df.groupby(['source', 'split']).label.mean().unstack().plot.bar(ax=ax[1], title='paraphrase rate per split')\n"
             "plt.tight_layout(); plt.show()"),
        md("## 3. Sentence types and lexical overlap\n"
           "`pair_type` = question / statement / mixed (from final `?`), `overlap_bin` = word-Jaccard bin. "
           "PAWS pairs almost all have high overlap - there lexical similarity says nothing about the label."),
        code("display(pd.crosstab(df.source, df.pair_type))\n"
             "display(df.groupby(['source', 'overlap_bin']).label.agg(['size', 'mean']).round(3))\n"
             "lens = df.assign(len1=df.sentence1.str.split().str.len(), len2=df.sentence2.str.split().str.len())\n"
             "display(lens.groupby('source')[['len1', 'len2', 'jaccard']].describe().T.round(2))\n"
             "fig, ax = plt.subplots(figsize=(8, 4))\n"
             "for s, g in df.groupby('source'):\n"
             "    ax.hist(g.jaccard, bins=40, alpha=0.5, density=True, label=s)\n"
             "ax.set_xlabel('word Jaccard overlap'); ax.legend(); plt.show()"),
        code("for s in ['qqp', 'mrpc', 'paws']:\n"
             "    print(f'--- {SOURCE_TYPE[s]}')\n"
             "    for r in df[df.source == s].sample(3, random_state=1).itertuples():\n"
             "        print(f'  [{r.label}] {r.sentence1}\\n      {r.sentence2}')"),
        md("## 4. Leakage check\nNo pair, no sentence (after normalisation) and no near-duplicate group may be "
           "shared between train, validation and test."),
        code("lc = leakage_check(df)\ndisplay(lc)\n"
             "assert (lc[['shared_pairs', 'shared_sentences', 'shared_groups']] == 0).all().all()\nprint('no leakage')"),
        md("## 5. Cross-dataset settings\nTrain/val come only from the two training sources; the test set is the "
           "held-out source's test portion (never used for training, early stopping or calibration)."),
        code("rows = []\n"
             "for name, cfg in CROSS_SETTINGS.items():\n"
             "    cs = cross_splits(name, df)\n"
             "    rows.append({'setting': name, 'train_on': '+'.join(cfg['train_sources']), 'test_on': cfg['test_source'],\n"
             "                 **{f'n_{k}': len(v) for k, v in cs.items()}})\n"
             "display(pd.DataFrame(rows))"),
    ]
    c += [
        md("## 6. Export: splits + figures + tables -> zip files to download\n"
           "Works on its own in a fresh session too (run the setup cell first): it reloads the dataset "
           "(or rebuilds the identical one).\n\n"
           "* `data_preparation_results.zip` (small) -> unzip inside your local `results/` folder -> "
           "`results/data_preparation/{figures, tables, report.json}`\n"
           "* `data_splits.zip` (~50 MB) -> `data_splits/{train, val, test}.parquet` "
           "(set `split_format='csv'` for CSV, ~3x larger)\n\n"
           "Download: right-hand panel -> **Output** (`/kaggle/working`), or the links printed below."),
        code("\n".join([
            "from IPython.display import FileLink, display",
            "from paraphrase.prepare import export_data_report",
            "df = common.load_unified()",
            "out = export_data_report(df, split_format='parquet')",
            "print('figures:', out['figures'])",
            "print('tables :', out['tables'])",
            "for k in ('report_zip', 'splits_zip'):",
            "    print(k, '->', out[k], f'({os.path.getsize(out[k]) / 1e6:.1f} MB)')",
            "    if ON_KAGGLE:",
            "        display(FileLink(os.path.relpath(out[k], '/kaggle/working')))",
        ])),
    ]
    save("01_data_preparation.ipynb", c)


# ----------------------------------------------------------------------------- model notebooks
COMMON_TAIL = [
    md("## Standard evaluation (unified test set - evaluated once, threshold fixed at 0.5)"),
    code("std = exp.evaluate_standard()\ndisplay(std)"),
    code("import matplotlib.pyplot as plt\nfrom paraphrase.experiment import plot_history, plot_confusion\n"
         "te = exp.splits['test']\n"
         "fig, ax = plt.subplots(1, 4, figsize=(20, 4))\n"
         "plot_history({'standard': exp.adapter.history.get('standard', [])}, ax=ax[0], title='validation accuracy')\n"
         "for a, s in zip(ax[1:], ['qqp', 'mrpc', 'paws']):\n"
         "    m = (te.source == s).values\n"
         "    plot_confusion(te[m], exp.test_prob[m], title=f'test - {s}', ax=a)\n"
         "plt.tight_layout(); exp.save_fig(fig, 'training_curve_and_confusion'); plt.show()"),
    md("### Per sentence type and per lexical-overlap bin (test set)"),
    code("display(exp.breakdown_table('pair_type'))\ndisplay(exp.breakdown_table('overlap_bin'))\n"
         "display(exp.breakdown_table('source_x_overlap'))"),
    md("## Prediction function - accepts ANY two texts\nThe four required examples, plus `p_swapped` = prediction "
       "with the two sentences swapped (must be identical: the model is order-invariant)."),
    code("display(exp.examples())\n"
         "predict = exp.adapter.pair_predictor(exp.model)\n"
         "def predict_paraphrase(s1, s2):\n"
         "    p = predict(s1, s2)\n"
         "    return {'label': 'Paraphrase' if p >= 0.5 else 'Not a Paraphrase', 'p_paraphrase': round(p, 4)}\n"
         "for s1, s2 in [('He drove to work this morning.', 'This morning he went to his job by car.'),\n"
         "               ('Flights from New York to Paris', 'Flights from Paris to New York')]:\n"
         "    print(s1, '|', s2, '->', predict_paraphrase(s1, s2))"),
    md("## Cross-dataset generalisation\nThree NEW models of the same architecture, each trained on two sources "
       "and tested on the unseen third one. `in_domain_acc` = the standard model on the very same test pairs."),
    code("if DEMO_ONLY:\n    print('DEMO_ONLY = True: cross-dataset models skipped')\nelse:\n    cross = exp.run_cross()\n    display(cross)"),
    code("if not DEMO_ONLY:\n  ct = cross.reset_index()\n  ax = ct.plot.bar(x='tested_on', y=['in_domain_acc', 'cross_acc'], figsize=(7, 4),\n"
         "                   title=f'{exp.name.upper()}: in-domain vs cross-dataset accuracy')\n  ax.set_ylim(0, 1); exp.save_fig(ax.figure, 'cross_dataset_accuracy'); plt.show()"),
    md("## Export: download links\n"
       "- `<model>_results.zip` -> unzip inside your local `results/` folder: `<model>_results.json`, "
       "`predictions/<model>_*.csv`, `<model>/figures/*.png`, `<model>/tables/*.csv`. "
       "Also attach this notebook's output to `07_model_comparison`. (Not made when `DEMO_ONLY = True`, so a "
       "partial run can never overwrite your full results.)\n"
       "- `<model>_model.zip` -> the trained model; unzip inside `D:\\nlpproject_data\\models\\` for the demo GUI "
       "(`demo.bat`).\n\n"
       "Download with the links below or from the right-hand panel -> **Output**."),
    code("from IPython.display import FileLink\n"
         "zips = [exp.export_model()] if DEMO_ONLY else [exp.finish(), exp.export_model()]\n"
         "for z in zips:\n"
         "    print(f'{os.path.basename(z)}: {os.path.getsize(z) / 1e6:.1f} MB')\n"
         "    if ON_KAGGLE:\n"
         "        display(FileLink(os.path.relpath(z, '/kaggle/working')))"),
]


def nb_recurrent(idx: int, cell: str):
    pretty = cell.upper()
    c = setup_cells(
        f"0{idx} - {pretty}: Siamese {pretty} paraphrase detector",
        f"Bidirectional {pretty} encoder over fine-tuned GloVe-300d embeddings, **ESIM-style cross-attention** "
        "(every word is softly aligned with the words of the other sentence and compared with "
        f"`[a, a~, a-a~, a*a~]`), a second bidirectional {pretty} composition layer, masked max+mean pooling, "
        "symmetric pair features `[u+v, |u-v|, u*v]` and an MLP. Swapping the two sentences gives the same "
        "prediction. RNN, LSTM and GRU share the exact same architecture and hyper-parameters; only the "
        "recurrent cell differs.\n\n"
        "Training: up to 30 epochs, early stopping when validation accuracy has not improved for 5 epochs "
        "(learning rate halved after each non-improving epoch); the best validation epoch is kept.\n\n"
        + DATA_TIP, GPU, demo_switch=True)
    c += [
        md("## Configuration"),
        code(f"from paraphrase.recurrent import RNNConfig\nfrom paraphrase.experiment import Experiment, RecurrentAdapter, SMOKE\n"
             f"cfg = RNNConfig(cell='{cell}', hidden=256, dropout=0.3, max_len=64, batch_size=128, lr=1e-3,\n"
             "                cross_attention=True,      # ESIM-style word-by-word alignment between the sentences\n"
             "                freeze_embeddings=False,   # fine-tune GloVe for the task\n"
             "                max_epochs=2 if SMOKE else 30, patience=5)   # early stopping on val accuracy\ncfg"),
        code("adapter = RecurrentAdapter(cfg)          # loads GloVe (downloaded once, ~480 MB)\n"
             f"exp = Experiment('{cell}', adapter)"),
        md("## Train (standard split; up to 30 epochs, early stopping on validation accuracy)"),
        code("exp.train_standard();"),
    ] + COMMON_TAIL
    save(f"0{idx}_{cell}.ipynb", c)


def nb_hmm():
    c = setup_cells(
        "05 - HMM: generative paraphrase detector",
        "Each pair becomes a sequence of per-word observations (best GloVe similarity to the other sentence, "
        "exact match, position distortion, IDF). Two Gaussian HMMs are trained with Baum-Welch - one on "
        "paraphrases, one on non-paraphrases - and a pair is scored by the per-token log-likelihood ratio, "
        "calibrated with Platt scaling on the validation split.\n\n"
        "For CPU time, each HMM is fitted on a random 50k sequences per class (the full training split is "
        "used for IDF statistics; evaluation always uses the full val/test sets).\n\n" + DATA_TIP,
        CPU + " Runtime ~1.5 h.", pip="hmmlearn", demo_switch=True)
    c += [
        md("## Configuration"),
        code("from paraphrase.hmm_model import HMMConfig\nfrom paraphrase.experiment import Experiment, HMMAdapter, SMOKE\n"
             "cfg = HMMConfig(n_states=5, n_iter=5 if SMOKE else 30, max_train_pairs_per_class=50_000)\ncfg"),
        code("adapter = HMMAdapter(cfg)\nexp = Experiment('hmm', adapter)"),
        md("## Train (Baum-Welch on train, Platt scaling on val)"),
        code("exp.train_standard();"),
        md("### Learned emission means per hidden state"),
        code("import pandas as pd\nfrom paraphrase.hmm_model import FEATURE_NAMES\n"
             "for name, h in [('paraphrase HMM', exp.model.hmm_pos), ('non-paraphrase HMM', exp.model.hmm_neg)]:\n"
             "    print(name)\n"
             "    t = pd.DataFrame(h.means_, columns=FEATURE_NAMES).assign(start_prob=h.startprob_).round(3)\n"
             "    exp.save_table(t, 'emission_means_' + ('paraphrase' if h is exp.model.hmm_pos else 'non_paraphrase'))\n"
             "    display(t)"),
    ] + COMMON_TAIL
    save("05_hmm.ipynb", c)


def nb_bert():
    c = setup_cells(
        "06 - Transformer (BERT): cross-encoder paraphrase detector",
        "`bert-base-uncased` fine-tuned as a cross-encoder: `[CLS] s1 [SEP] s2 [SEP]` -> linear -> 2 classes. "
        "Pairs are put in canonical order (also at prediction time), so (A, B) and (B, A) get the same score.\n\n"
        "Budget on a T4: ~2 x 25 min for the standard model (2 epochs), then 1 epoch for each cross-dataset "
        "model; total ~2-2.5 h.\n\n" + DATA_TIP, GPU, demo_switch=True)
    c += [
        md("## Configuration"),
        code("from paraphrase.bert_model import BertConfig\nfrom paraphrase.experiment import Experiment, BertAdapter, SMOKE\n"
             "cfg = BertConfig(model_name=os.environ.get('NLP_BERT_MODEL', 'bert-base-uncased'), max_len=128,\n"
             "                 batch_size=8 if SMOKE else 32, grad_accum=1, lr=2e-5, epochs=1 if SMOKE else 2,\n"
             "                 warmup_ratio=0.06, fp16=True, evals_per_epoch=1 if SMOKE else 3)\n"
             "adapter = BertAdapter(cfg, cross_epochs=1)\ncfg"),
        code("exp = Experiment('bert', adapter)"),
        md("## Fine-tune (standard split; best checkpoint by validation accuracy)"),
        code("exp.train_standard();"),
    ] + COMMON_TAIL
    save("06_bert.ipynb", c)


# ----------------------------------------------------------------------------- 07 comparison
def nb_compare():
    c = setup_cells(
        "07 - Model comparison: RNN vs LSTM vs GRU vs HMM vs BERT",
        "Reads the saved results of the five model notebooks - nothing is retrained.\n\n"
        "**Before running:** *Add Input -> Notebooks* and attach the outputs of `02_rnn`, `03_lstm`, `04_gru`, "
        "`05_hmm`, `06_bert` (and optionally `01_data_preparation`). Every number and conclusion below is "
        "computed from those files.",
        "Accelerator **GPU T4** (only for the live prediction demo; None also works), Internet **ON**.",
        pip="hmmlearn")
    c += [
        code("import pandas as pd, numpy as np, matplotlib.pyplot as plt\n"
             "from IPython.display import Markdown, display\n"
             "from paraphrase import analysis as A\n"
             "pd.set_option('display.precision', 4)\n"
             "res = A.load_all()"),
        md("## 1. Standard test performance (same unified test split for all models)"),
        code("display(A.overall_table(res).round(4))\n"
             "display(A.significance_table(res).round(4))"),
        code("acc = A.standard_table(res)\nf1 = A.standard_table(res, 'f1')\n"
             "try:\n"
             "    df = common.load_unified(verbose=False)\n"
             "    base = A.majority_baseline(df[df.split == 'test'])\n"
             "    acc.loc['majority-class baseline'] = [base['overall']] + [base[s] for s in common.SOURCES]\n"
             "except Exception as e:\n"
             "    print('baseline skipped:', e)\n"
             "print('accuracy by source'); display(acc.round(4))\nprint('F1 by source'); display(f1.round(4))\n"
             "ax = A.standard_table(res).plot.bar(figsize=(10, 4), title='test accuracy by source', rot=0)\n"
             "ax.set_ylim(0.4, 1); ax.legend(loc='lower right'); A.save_fig(ax.figure, 'accuracy_by_source'); plt.show()"),
        md("## 2. Consistency across questions, news sentences and challenging (PAWS / high-overlap) pairs"),
        code("display(A.consistency_table(res).round(4))\n"
             "print('accuracy by sentence type'); display(A.breakdown_table(res, 'pair_type').round(4))\n"
             "ob = A.breakdown_table(res, 'overlap_bin')\nprint('accuracy by lexical-overlap bin'); display(ob.round(4))\n"
             "print('accuracy by source x overlap'); display(A.breakdown_table(res, 'source_x_overlap').round(4))\n"
             "ax = ob.plot.bar(figsize=(9, 4), rot=0, title='accuracy by word-overlap bin'); ax.set_ylim(0.3, 1)\n"
             "A.save_fig(ax.figure, 'accuracy_by_overlap'); plt.show()"),
        md("## 3. Cross-dataset generalisation (held-out source never seen during training / validation)\n"
           "Kept separate from the standard results above. `in_domain_acc` is the standard model on exactly the same "
           "test pairs, so `acc_drop` isolates the effect of never having seen that domain."),
        code("ct = A.cross_table(res)\ndisplay(ct.round(4))\ndisplay(A.cross_summary(res).round(4))"),
        code("piv = ct.pivot(index='held_out', columns='model', values='cross_acc')\n"
             "fig, ax = plt.subplots(1, 2, figsize=(14, 4))\n"
             "piv.plot.bar(ax=ax[0], rot=0, title='cross-dataset accuracy (held-out source)'); ax[0].set_ylim(0.3, 1)\n"
             "ct.pivot(index='held_out', columns='model', values='acc_drop').plot.bar(ax=ax[1], rot=0,\n"
             "    title='accuracy drop: in-domain -> cross-dataset')\n"
             "plt.tight_layout(); A.save_fig(fig, 'cross_dataset'); plt.show()"),
        md("## 4. The four required example pairs (standard models)"),
        code("display(A.examples_table(res))"),
        md("## 5. Findings (generated from the results above)"),
        code("display(Markdown(A.findings(res)))"),
        md("## 6. One prediction function, any two texts, all five models"),
        code("from paraphrase.predictors import load_predictor, MODEL_NAMES\n"
             "preds = {}\n"
             "for m in MODEL_NAMES:\n"
             "    try:\n"
             "        preds[m] = load_predictor(m)\n"
             "    except Exception as e:\n"
             "        print(f'{m}: not available ({e})')\n"
             "def compare(s1, s2):\n"
             "    return pd.Series({A.PRETTY[m]: round(f(s1, s2), 3) for m, f in preds.items()}, name='P(paraphrase)')\n"
             "pairs = [(a, b) for a, b, _ in common.EXAMPLES] + [\n"
             "    ('Flights from New York to Florida', 'Flights from Florida to New York'),\n"
             "    ('She is not happy with the results.', 'She is unhappy with the results.')]\n"
             "display(pd.DataFrame({f'{a} | {b}': compare(a, b) for a, b in pairs}).T)"),
        md("## 7. Export: everything in one zip\n"
           "`comparison_results.zip` -> unzip inside your local `results/` folder: "
           "`comparison/{figures/*.png, tables/*.csv, findings.md}`."),
        code("from IPython.display import FileLink\n"
             "zip_path = A.export_comparison(res)\n"
             "if ON_KAGGLE:\n"
             "    display(FileLink(os.path.relpath(zip_path, '/kaggle/working')))"),
        md("## 8. Discussion\n_Write your interpretation here, citing the tables above (e.g. why BERT's cross-encoder "
           "handles PAWS word-order swaps, why bag-of-embedding models confuse high-overlap non-paraphrases, which "
           "held-out domain is hardest and why)._"),
    ]
    save("07_model_comparison.ipynb", c)


# ----------------------------------------------------------------------------- 08 demo
def nb_demo():
    c = setup_cells(
        "08 - Demo GUI: test every model on your own sentences",
        "A small web app (Gradio): type two texts, all trained models give P(paraphrase) side by side.\n\n"
        "**Before running:** *Add Input -> Notebooks* and attach the outputs of `02_rnn`, `03_lstm`, `04_gru`, "
        "`05_hmm`, `06_bert`. The trained weights are in their `artifacts/models/<model>_standard/` folders "
        "(committed runs only). Models that are not attached are simply left out of the demo.\n\n"
        "Run this notebook **interactively** (not as a commit): the last cell prints a public "
        "`https://....gradio.live` link that works while the session is open (about 72 h max).",
        "Accelerator **GPU T4**, Internet **ON**.",
        pip="hmmlearn gradio")
    c += [
        md("## 1. Which trained models are attached?"),
        code("from paraphrase.demo import Demo, available_models, EXAMPLES\n"
             "print('models found:', available_models())"),
        md("## 2. Load them and check one pair without the GUI"),
        code("import pandas as pd\n"
             "demo = Demo()\n"
             "pd.DataFrame(demo.predict(*EXAMPLES[4])).round(4)"),
        md("## 3. Start the GUI\nOpen the `gradio.live` link printed below (or use the app inline). "
           "Stop it with the stop button of this cell."),
        code("demo.app().launch(share=True, debug=True)"),
    ]
    save("08_demo.ipynb", c)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=REPO_URL, help="GitHub URL the notebooks clone")
    ap.add_argument("--branch", default=BRANCH)
    args = ap.parse_args()
    REPO_URL, BRANCH = args.repo, args.branch
    nb_data()
    nb_recurrent(2, "rnn")
    nb_recurrent(3, "lstm")
    nb_recurrent(4, "gru")
    nb_hmm()
    nb_bert()
    nb_compare()
    nb_demo()
