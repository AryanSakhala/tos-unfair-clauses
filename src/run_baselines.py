"""Run majority / keyword / TF-IDF baselines and save scores in the same format as train.py."""
import json
import time

import numpy as np

from baselines import keyword_predict, majority_predict, tfidf_mlp, tfidf_svm
from config import RESULTS
from data import all_eval_sets, load_unfair_tos
from metrics import tune_thresholds


def save(name, probs, th, secs):
    np.savez_compressed(RESULTS / "preds" / f"{name}.npz", thresholds=th,
                        **{f"{k}_probs": v.astype(np.float32) for k, v in probs.items()})
    json.dump({"model": name, "train_seconds": secs, "thresholds": th.tolist()},
              open(RESULTS / f"train_{name}.json", "w"), indent=2)
    print(f"{name}: done in {secs:.1f}s")


def main():
    (RESULTS / "preds").mkdir(parents=True, exist_ok=True)
    sets = all_eval_sets(load_unfair_tos())
    tr_x, tr_y = sets["train"]

    for name, fn in [("majority", majority_predict), ("keyword", keyword_predict)]:
        t = time.time()
        save(name, {k: fn(x) for k, (x, _) in sets.items()}, np.full(8, 0.5), time.time() - t)

    for name, builder in [("tfidf-svm", tfidf_svm), ("tfidf-mlp", tfidf_mlp)]:
        t = time.time()
        score = builder(tr_x, tr_y)
        probs = {k: score(x) for k, (x, _) in sets.items()}
        save(name, probs, tune_thresholds(sets["dev"][1], probs["dev"]), time.time() - t)


if __name__ == "__main__":
    main()
