"""Start the paraphrase demo GUI locally:   D:\\nlpenv\\Scripts\\python run_demo.py

The trained models must be in <models folder>/<model>_standard/ (rnn, lstm, gru, hmm, bert), e.g. after
unzipping the `artifacts/models/...` folders from the Kaggle notebook outputs. Default models folder:
D:/nlpproject_data/models  (change with --models).  Add --share for a temporary public link.
"""
import argparse
import os
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--models", default="D:/nlpproject_data/models", help="folder holding <model>_standard/")
ap.add_argument("--share", action="store_true", help="also create a public gradio.live link")
ap.add_argument("--port", type=int, default=7860)
args = ap.parse_args()

models = Path(args.models).resolve()
os.environ["NLP_DATA_ROOT"] = str(models.parent)          # MODEL_DIR = NLP_DATA_ROOT/models
if models.name != "models":
    sys.exit(f"--models must point to a folder named 'models' (got {models})")
os.environ.setdefault("NLP_CACHE_ROOT", "D:/nlpproject_data")   # GloVe for the HMM is cached here
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from paraphrase.demo import available_models, launch  # noqa: E402
from paraphrase.predictors import MODEL_NAMES  # noqa: E402

found = available_models()
for m in MODEL_NAMES:
    print(f"  {m:5s} {'found' if m in found else 'MISSING  (expected ' + str(models / (m + '_standard')) + ')'}")
if not found:
    sys.exit(f"\nNo trained model in {models}.\nDownload the artifacts/models/<model>_standard folders from the "
             "Output tab of your committed Kaggle runs and put them there, then run this again.")
print("\nStarting the demo - it opens in your browser (stop with Ctrl+C) ...")
launch(share=args.share, server_port=args.port, inbrowser=True)
