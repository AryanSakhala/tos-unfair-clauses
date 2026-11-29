"""Re-score saved fine-tuned models on every evaluation set without retraining.

Use after adding/annotating ToS-2026 or editing the probes:
    python src/rescore.py                 # all models found in models/
    python src/rescore.py legalbert-small
Thresholds stay the dev-tuned ones saved at training time.
"""
import sys

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import json

from config import MODEL_ZOO, MODELS, RESULTS
from data import all_eval_sets, load_unfair_tos
from train import predict_probs


def main():
    names = sys.argv[1:] or [n for n in MODEL_ZOO if (MODELS / n / "thresholds.json").exists()]
    sets = all_eval_sets(load_unfair_tos())
    for n in names:
        d = MODELS / n
        tok = AutoTokenizer.from_pretrained(d)
        model = AutoModelForSequenceClassification.from_pretrained(d, dtype=torch.float32)  # weights ship as fp16
        cfg = json.load(open(d / "thresholds.json"))
        with torch.no_grad():
            probs = {k: predict_probs(model, tok, x, cfg["max_len"]) for k, (x, _) in sets.items()}
        np.savez_compressed(RESULTS / "preds" / f"{n}.npz", thresholds=np.array(cfg["thresholds"]),
                            **{f"{k}_probs": v for k, v in probs.items()})
        print(f"rescored {n} on {list(probs)}")


if __name__ == "__main__":
    main()
