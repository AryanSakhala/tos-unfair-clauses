"""Fine-tune a compact encoder (DistilRoBERTa / Legal-BERT-small) for multi-label unfair-clause
detection with class-weighted BCE, then tune per-label thresholds on dev.

Runs on CPU in minutes (short sentences + dynamic padding). Example:
    python src/train.py --model legalbert-small --epochs 4
"""
from __future__ import annotations

import argparse
import json
import random
import time

import numpy as np
import torch
from torch import nn
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from config import MODEL_ZOO, MODELS, NUM_LABELS, RESULTS, SEED
from data import all_eval_sets, load_unfair_tos
from metrics import all_metrics, tune_thresholds


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


@torch.no_grad()
def predict_probs(model, tok, texts, max_len, bs=64):
    model.eval()
    order = np.argsort([len(t) for t in texts])  # length-sorted batches = less padding
    out = np.zeros((len(texts), NUM_LABELS), dtype=np.float32)
    for i in range(0, len(texts), bs):
        idx = order[i:i + bs]
        enc = tok([texts[k] for k in idx], truncation=True, max_length=max_len,
                  padding=True, return_tensors="pt")
        out[idx] = torch.sigmoid(model(**enc).logits).numpy()
    return out


def bce_from_probs(probs, Y, loss_fn):
    """Mean weighted BCE on a set (used to plot train-vs-dev loss = overfitting check)."""
    p = torch.tensor(probs).clamp(1e-6, 1 - 1e-6)
    logits = torch.log(p / (1 - p))
    return float(loss_fn(logits, torch.tensor(Y, dtype=torch.float32)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="legalbert-small", choices=list(MODEL_ZOO))
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--pos-weight-cap", type=float, default=30.0)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--limit", type=int, default=0, help="subsample train (smoke tests)")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--no-train-eval", action="store_true",
                    help="skip re-scoring the whole train set each epoch (saves ~20%% time; "
                         "train-side curves are then left empty)")
    args = ap.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    set_seed(args.seed)
    name = args.model + (f"-{args.tag}" if args.tag else "")
    (RESULTS / "preds").mkdir(parents=True, exist_ok=True)

    data = load_unfair_tos()
    sets = all_eval_sets(data)
    tr_x, tr_y = sets["train"]
    if args.limit:
        tr_x, tr_y = tr_x[:args.limit], tr_y[:args.limit]
    dv_x, dv_y = sets["dev"]

    hf = MODEL_ZOO[args.model]
    tok = AutoTokenizer.from_pretrained(hf)
    model = AutoModelForSequenceClassification.from_pretrained(
        hf, num_labels=NUM_LABELS, problem_type="multi_label_classification")

    # Class-weighted BCE: pos_weight = neg/pos, capped so rare labels don't explode.
    pos = tr_y.sum(0).clip(min=1)
    pw = torch.tensor(((len(tr_y) - pos) / pos).clip(1, args.pos_weight_cap), dtype=torch.float32)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pw)
    print("pos_weight:", np.round(pw.numpy(), 1).tolist())

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * ((len(tr_x) + args.bs - 1) // args.bs)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, s / max(1, 0.1 * steps)) * max(0.0, (steps - s) / steps))

    history, best, best_state = [], -1, None
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        perm = np.random.permutation(len(tr_x))
        run = 0.0
        for b, i in enumerate(range(0, len(perm), args.bs)):
            idx = perm[i:i + args.bs]
            enc = tok([tr_x[k] for k in idx], truncation=True, max_length=args.max_len,
                      padding=True, return_tensors="pt")
            loss = loss_fn(model(**enc).logits, torch.tensor(tr_y[idx], dtype=torch.float32))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            run += loss.item()
            if b % 50 == 0:
                print(f"  ep{ep} step {b} loss {loss.item():.4f}  ({time.time()-t0:.0f}s)", flush=True)

        # Per-epoch train vs dev diagnostics (overfitting check).
        dv_p = predict_probs(model, tok, dv_x, args.max_len)
        dv_m = all_metrics(dv_y, dv_p >= .5)
        if args.no_train_eval:
            tr_loss, tr_m = None, {"strict_macro_f1": None, "strict_micro_f1": None}
        else:
            tr_p = predict_probs(model, tok, tr_x, args.max_len)
            tr_loss, tr_m = bce_from_probs(tr_p, tr_y, loss_fn), all_metrics(tr_y, tr_p >= .5)
        rec = {
            "epoch": ep, "train_loss_running": run / (b + 1),
            "train_loss": tr_loss,
            "dev_loss": bce_from_probs(dv_p, dv_y, loss_fn),
            "train_strict_macro_f1": tr_m["strict_macro_f1"], "dev_strict_macro_f1": dv_m["strict_macro_f1"],
            "train_strict_micro_f1": tr_m["strict_micro_f1"], "dev_strict_micro_f1": dv_m["strict_micro_f1"],
            "elapsed_s": time.time() - t0,
        }
        history.append(rec)
        print(json.dumps(rec), flush=True)
        if dv_m["strict_macro_f1"] > best:
            best = dv_m["strict_macro_f1"]
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            rec["best"] = True

    model.load_state_dict(best_state)
    best_ep = max(history, key=lambda r: r["dev_strict_macro_f1"])["epoch"]
    print(f"best epoch {best_ep} (dev strict macro-F1 {best:.4f}); total {time.time()-t0:.0f}s")

    # Score every evaluation set with the selected checkpoint.
    probs = {k: predict_probs(model, tok, x, args.max_len) for k, (x, _) in sets.items()}
    th = tune_thresholds(sets["dev"][1], probs["dev"])
    np.savez_compressed(RESULTS / "preds" / f"{name}.npz", thresholds=th,
                        **{f"{k}_probs": v for k, v in probs.items()})
    json.dump({"model": hf, "args": vars(args), "best_epoch": best_ep, "history": history,
               "thresholds": th.tolist(), "train_seconds": time.time() - t0},
              open(RESULTS / f"train_{name}.json", "w"), indent=2)

    out = MODELS / name
    model.save_pretrained(out); tok.save_pretrained(out)
    json.dump({"thresholds": th.tolist(), "max_len": args.max_len}, open(out / "thresholds.json", "w"))
    te = all_metrics(sets["test"][1], probs["test"] >= th)
    print("TEST " + json.dumps({k: round(v, 4) for k, v in te.items() if not isinstance(v, list)}))
    print(f"saved {out}  (total {(time.time()-t0)/60:.1f} min)")


if __name__ == "__main__":
    main()
