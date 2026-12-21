"""Interactive demo: type two texts, every trained model says whether they are paraphrases.

    python -m paraphrase.demo            (from src/, local)  -> opens http://127.0.0.1:7860
    from paraphrase.demo import launch; launch()             (notebook / Kaggle: public share link)

Models are looked up like everywhere else in the project: MODEL_DIR/<name>_standard, else the output of
an attached Kaggle notebook (/kaggle/input/**/models/<name>_standard). Missing models are skipped.
"""
from __future__ import annotations

import html
import time

from .common import find_model_dir
from .predictors import MODEL_NAMES, load_predictor

PRETTY = {"rnn": "RNN", "lstm": "LSTM", "gru": "GRU", "hmm": "HMM", "bert": "BERT"}

EXAMPLES = [  # the four required pairs + harder cases
    ["The weather is very beautiful today.", "Today's weather is really nice."],
    ["The cat is sleeping on the sofa.", "The dog is playing in the garden."],
    ["How can I learn Python?", "What is the best way to study Python?"],
    ["The company increased its profits this year.", "The company reported a decline in annual revenue."],
    ["Flights from New York to Florida are cheap.", "Flights from Florida to New York are cheap."],
    ["What is the best way to lose weight?", "How can I lose weight quickly?"],
    ["The match was postponed because of heavy rain.", "Heavy rain caused the game to be delayed."],
]


def available_models() -> list[str]:
    out = []
    for m in MODEL_NAMES:
        try:
            find_model_dir(f"{m}_standard")
            out.append(m)
        except FileNotFoundError:
            pass
    return out


def test_accuracy() -> dict:
    """Standard test accuracy of each model, from its saved results (shown next to the prediction)."""
    from .common import load_results

    acc = {}
    for m in MODEL_NAMES:
        try:
            acc[m] = load_results(m)["standard"]["test"]["overall"]["accuracy"]
        except Exception:
            pass
    return acc


class Demo:
    def __init__(self, models: list[str] | None = None, verbose: bool = True):
        self.models = models or available_models()
        if not self.models:
            raise FileNotFoundError("no trained model found: attach the model notebooks' outputs "
                                    "(Kaggle) or copy the <model>_standard folders into MODEL_DIR (local)")
        self.acc = test_accuracy()
        self.predictors, glove = {}, None
        for m in self.models:
            t = time.time()
            if m == "hmm":
                from .embeddings import load_glove
                glove = glove or load_glove()
            self.predictors[m] = load_predictor(m, glove=glove)
            if verbose:
                print(f"loaded {PRETTY[m]:5s} ({time.time() - t:.0f}s)")

    def predict(self, s1: str, s2: str, models=None) -> list[dict]:
        rows = []
        for m in models or self.models:
            t = time.time()
            p = float(self.predictors[m](s1, s2))
            rows.append({"model": PRETTY[m], "p": p, "label": "Paraphrase" if p >= 0.5 else "Not a paraphrase",
                         "ms": 1000 * (time.time() - t), "test_acc": self.acc.get(m)})
        return rows

    def render(self, s1: str, s2: str, models) -> str:
        if not s1.strip() or not s2.strip():
            return "<p>Type two sentences.</p>"
        if not models:
            return "<p>Select at least one model.</p>"
        rows = self.predict(s1, s2, [m for m in self.models if PRETTY[m] in models])
        votes = sum(r["p"] >= 0.5 for r in rows)

        def row(r):
            yes = r["p"] >= 0.5
            acc = "" if r["test_acc"] is None else f"{r['test_acc']:.3f}"
            return (f"<tr><td><b>{r['model']}</b></td>"
                    f"<td style='color:{'#1a7f37' if yes else '#c62828'};font-weight:600'>{r['label']}</td>"
                    "<td style='min-width:220px'><div style='background:#e6e6e6;border-radius:4px;height:14px'>"
                    f"<div style='width:{100 * r['p']:.1f}%;height:14px;border-radius:4px;"
                    f"background:{'#2e9e4f' if yes else '#d9534f'}'></div></div></td>"
                    f"<td>{r['p']:.3f}</td><td>{acc}</td><td>{r['ms']:.0f} ms</td></tr>")

        body = "".join(row(r) for r in rows)
        return (f"<p><b>{votes} of {len(rows)}</b> models say <i>paraphrase</i> "
                f"(threshold 0.5).</p>"
                "<table style='width:100%;border-collapse:collapse' cellpadding='6'>"
                "<tr style='text-align:left;border-bottom:1px solid #999'><th>Model</th><th>Prediction</th>"
                "<th>P(paraphrase)</th><th></th><th>Test acc.</th><th>Time</th></tr>"
                f"{body}</table>"
                f"<p style='color:#777;font-size:0.85em'>Pair: “{html.escape(s1)}” / “{html.escape(s2)}”. "
                "Test acc. = accuracy on the shared test set (QQP + MRPC + PAWS).</p>")

    def app(self):
        import gradio as gr

        names = [PRETTY[m] for m in self.models]
        with gr.Blocks(title="Paraphrase detection demo") as ui:
            gr.Markdown("# Paraphrase detection: RNN vs LSTM vs GRU vs HMM vs BERT\n"
                        "Type any two texts (questions, statements, news sentences). Every model trained on the "
                        "same QQP + MRPC + PAWS split gives its probability that they mean the same thing.")
            with gr.Row():
                s1 = gr.Textbox(label="Text 1", lines=3)
                s2 = gr.Textbox(label="Text 2", lines=3)
            models = gr.CheckboxGroup(names, value=names, label="Models")
            with gr.Row():
                go = gr.Button("Compare", variant="primary")
                swap = gr.Button("Swap texts")
            out = gr.HTML()
            gr.Examples(EXAMPLES, inputs=[s1, s2], label="Examples (first four = the required pairs)")
            go.click(self.render, [s1, s2, models], out)
            s2.submit(self.render, [s1, s2, models], out)
            swap.click(lambda a, b: (b, a), [s1, s2], [s1, s2])
        return ui


def launch(models: list[str] | None = None, share: bool | None = None, **kw):
    """Start the demo. share=None -> public link on Kaggle/Colab, local only otherwise."""
    import os

    if share is None:
        share = os.path.exists("/kaggle/working")
    ui = Demo(models).app()
    return ui.launch(share=share, **kw)


if __name__ == "__main__":
    launch(inbrowser=True)
