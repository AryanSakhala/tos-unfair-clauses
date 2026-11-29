"""Flag potentially unfair clauses in a ToS document with a fine-tuned model.

    python src/predict.py --model legalbert-small --file my_terms.txt
    python src/predict.py --text "We may terminate your account at any time."

Output is a reading aid, not legal advice: a sentence with no flag may still be unfair.
"""
import argparse
import json
import sys

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from config import LABELS, MODELS
from data import lexglue_normalize
from tos2026 import split_sentences


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="legalbert-small")
    ap.add_argument("--file")
    ap.add_argument("--text")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--raw", action="store_true", help="skip LexGLUE-style normalisation (not recommended)")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252
    if not (a.file or a.text):
        ap.error("give --file or --text")

    d = MODELS / a.model
    tok = AutoTokenizer.from_pretrained(d)
    model = AutoModelForSequenceClassification.from_pretrained(d, dtype=torch.float32)  # weights ship as fp16.eval()
    cfg = json.load(open(d / "thresholds.json"))
    th, max_len = np.array(cfg["thresholds"]), cfg["max_len"]

    raw = open(a.file, encoding="utf-8").read() if a.file else a.text
    sents = [s for _, s in split_sentences(raw)] or [raw.strip()]
    model_in = sents if a.raw else [lexglue_normalize(s) for s in sents]
    out = []
    with torch.no_grad():
        for i in range(0, len(sents), 32):
            enc = tok(model_in[i:i + 32], truncation=True, max_length=max_len, padding=True, return_tensors="pt")
            pr = torch.sigmoid(model(**enc).logits).numpy()
            for s, p in zip(sents[i:i + 32], pr):
                flags = {LABELS[j]: round(float(p[j]), 3) for j in np.where(p >= th)[0]}
                out.append({"sentence": s, "flags": flags})
    if a.json:
        print(json.dumps(out, indent=2))
        return
    n = sum(bool(o["flags"]) for o in out)
    print(f"{n} of {len(out)} sentences flagged as potentially unfair\n")
    for o in out:
        if o["flags"]:
            print("⚠ " + ", ".join(f"{k} ({v:.2f})" for k, v in o["flags"].items()))
            print("   " + o["sentence"] + "\n")


if __name__ == "__main__":
    main()
