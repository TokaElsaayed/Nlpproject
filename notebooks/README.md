# Paraphrase detection on Kaggle: RNN vs LSTM vs GRU vs HMM vs BERT

The model code lives once, in `src/paraphrase/`. Each notebook holds only its experiment
steps. Its first cell clones this GitHub repository (or pulls it if already cloned) and
imports the package from there.

## One-time setup

1. Push this project to GitHub (repo root = the folder that contains `src/` and `notebooks/`).
2. Set the repository URL in the notebooks, either way:
   * regenerate them: `python kaggle/build_notebooks.py --repo https://github.com/<user>/<repo>.git`
   * or edit `REPO_URL = ...` in the first code cell of each notebook.
3. **Private repo:** in each Kaggle notebook, open *Add-ons -> Secrets* and add `GITHUB_TOKEN`,
   a GitHub personal access token with read access to the repo. Public repos need nothing.

After changing anything in `src/`, run `git push`. Every notebook uses the latest commit on its
next run; the setup cell prints the commit it is using.

## Run order on Kaggle

For each notebook: **Create → New Notebook → File → Import Notebook** (upload the `.ipynb`, or paste its GitHub URL), then set the options in
the side panel (**Session options**). Turn **Internet ON** for all of them (the datasets, GloVe
and BERT are downloaded from the Hugging Face Hub; this needs a phone-verified Kaggle account).
Then **Save Version → Save & Run All (Commit)** so the run continues in the background and its
output is kept.

| # | notebook | accelerator | approx. runtime (T4) |
|---|----------|-------------|-----------------------|
| 01 | `01_data_preparation` | None | ~5 min |
| 02 | `02_rnn` | GPU T4 | ~30–60 min |
| 03 | `03_lstm` | GPU T4 | ~30–60 min |
| 04 | `04_gru` | GPU T4 | ~30–60 min |
| 05 | `05_hmm` | None (CPU) | ~1.5 h |
| 06 | `06_bert` | GPU T4 | ~2–2.5 h |
| 07 | `07_model_comparison` | GPU T4 or None | ~5 min |

* Notebooks 02–06 are independent and can run at the same time. Optionally attach the output
  of 01 (**Add Input → Notebooks**) to skip the dataset build; without it each notebook rebuilds
  the identical dataset. Each notebook prints a **split fingerprint**. It must be the same
  everywhere (07 checks this automatically).
* **07** needs the outputs of 02–06 attached as inputs (**Add Input → Notebooks →** your five
  notebooks). It retrains nothing. It reads `results/*_results.json`,
  `results/predictions/*.csv` and the saved standard models.
* Choose T4 rather than P100 for the GPU: recent PyTorch builds on Kaggle no longer support the P100.
* Quick pipeline test: uncomment `os.environ['NLP_SMOKE'] = '1'` in the first code cell. The run
  then takes a few minutes on a tiny subsample, and its numbers mean nothing.

## What each model notebook produces

* **Standard test performance:** one evaluation on the unified test split (threshold 0.5), shown
  overall, per source (QQP questions / MRPC news / PAWS adversarial), per sentence type and per
  lexical-overlap bin.
* **The four required examples:** each pair is also scored with its two sentences swapped, to
  check that the model ignores sentence order.
* **Cross-dataset generalisation**, reported separately: three new models, each trained on two
  sources and tested on the unseen third. Each is compared with the standard model's score on the
  same test pairs.
* Saved to `/kaggle/working/results/` and `/kaggle/working/artifacts/models/<model>_standard`.

## Shared protocol (identical for all five models)

* QQP (train + validation; the GLUE test split has no labels), MRPC (all) and PAWS labeled_final
  (all) are combined into `sentence1, sentence2, label, source`.
* Cleaning steps:
  * drop missing or invalid records, and pairs whose two sentences are identical;
  * put each pair in a canonical order, so (A,B) and (B,A) count as the same pair;
  * drop exact duplicates;
  * drop every copy of a pair whose copies have conflicting labels;
  * drop pairs that appear in more than one source.
* Leakage groups: a union-find links sentences that are identical after normalisation, or that
  have the same bag of words. A sentence or its near-duplicate therefore never appears in two splits.
* Split: 70/15/15, assigned per source and stratified by label, moving whole groups at a time.
  Very large QQP hub groups go to train. The notebook checks that the splits share 0 pairs,
  0 sentences and 0 groups.
* Cross-dataset runs use only the training and validation portions of the two training sources.
  The held-out source's test portion is never used for training, early stopping or calibration.
