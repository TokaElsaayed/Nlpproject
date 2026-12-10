"""Load any of the five saved standard models behind one interface: predict(s1, s2) -> P(paraphrase)."""
from __future__ import annotations

MODEL_NAMES = ["rnn", "lstm", "gru", "hmm", "bert"]


def load_predictor(name: str, glove=None):
    if name in ("rnn", "lstm", "gru"):
        from .recurrent import load_siamese, make_predictor

        model, vocab = load_siamese(f"{name}_standard")
        return make_predictor(model, vocab)
    if name == "hmm":
        from .hmm_model import HMMParaphraseClassifier

        return HMMParaphraseClassifier.load("hmm_standard", glove=glove).predict_pair
    if name == "bert":
        from .bert_model import load_bert, make_predictor

        model, tok = load_bert("bert_standard")
        return make_predictor(model, tok)
    raise ValueError(name)


def predict_paraphrase(s1: str, s2: str, model: str = "bert", _cache={}) -> dict:
    """Public prediction function: accepts ANY two texts (questions, statements, news...)."""
    if model not in _cache:
        _cache[model] = load_predictor(model)
    p = _cache[model](s1, s2)
    return {"label": "Paraphrase" if p >= 0.5 else "Not a Paraphrase", "p_paraphrase": round(p, 4)}
