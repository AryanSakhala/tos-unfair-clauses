"""ToS-2026 out-of-time test set tooling.

Workflow (see data/tos2026/README.md):
  1. Paste each service's ToS text, copied manually, into data/tos2026/raw/<service>.txt
  2. python src/tos2026.py prepare        -> sentences.csv + annotator_A.csv + annotator_B.csv
  3. Two members independently fill in the 0/1 label columns of their own sheet
  4. python src/tos2026.py agree          -> Cohen's kappa report + disagreements.csv
  5. Discuss each disagreement, fill the final_* columns in disagreements.csv
  6. python src/tos2026.py finalize       -> tos2026_gold.csv (picked up automatically by train/eval)
"""
from __future__ import annotations

import argparse
import json
import re

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from config import DATA, SHORT

D = DATA / "tos2026"
RELEVANT_HEADINGS = re.compile(
    r"(dispute|arbitrat|governing law|jurisdiction|terminat|suspen|changes? to|modif|amend|"
    r"liabilit|warrant|disclaim|indemn|content|removal|acceptance|agree|licen|artificial intelligence|\bai\b|output|train)", re.I)
ABBREV = re.compile(r"\b(e\.g|i\.e|etc|inc|ltd|llc|co|corp|u\.s|no|vs|mr|ms|dr|st)\.$", re.I)


def split_sentences(text: str) -> list[tuple[str, str]]:
    """Return (section_heading, sentence) pairs. Short title-like lines become the current heading."""
    out, heading = [], ""
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        words = line.split()
        if len(words) <= 10 and not line.endswith((".", ";", ":", ",")):
            heading = line
            continue
        parts, buf = re.split(r"(?<=[.!?;])\s+(?=[\"'(\[]?[A-Z0-9])", line), ""
        for p in parts:  # re-join false splits after abbreviations
            buf = f"{buf} {p}".strip()
            if ABBREV.search(buf):
                continue
            if len(buf.split()) >= 4:
                out.append((heading, buf))
            buf = ""
        if buf and len(buf.split()) >= 4:
            out.append((heading, buf))
    return out


def prepare(target: int, seed: int):
    raw = sorted((D / "raw").glob("*.txt"))
    if not raw:
        raise SystemExit(f"No raw ToS files in {D/'raw'} - paste each service's terms as <service>.txt")
    rows = []
    for f in raw:
        for k, (h, s) in enumerate(split_sentences(f.read_text(encoding="utf-8"))):
            rows.append({"id": f"{f.stem}_{k:04d}", "service": f.stem, "section": h, "text": s,
                         "relevant_section": bool(RELEVANT_HEADINGS.search(h))})
    df = pd.DataFrame(rows)
    df.to_csv(D / "sentences.csv", index=False)
    rel = df[df.relevant_section]
    rest = df[~df.relevant_section]
    n_rand = max(0, min(len(rest), target - len(rel)))
    sample = pd.concat([rel, rest.sample(n=n_rand, random_state=seed)]).sample(frac=1, random_state=seed)
    print(f"{len(df)} sentences from {len(raw)} services; sampled {len(rel)} relevant-section + {n_rand} random")
    sheet = sample[["id", "service", "section", "text"]].copy()
    for c in SHORT:
        sheet[c] = ""
    sheet["other_unfair"] = ""   # 1 = seems unfair but fits none of the 8 categories (e.g. AI training)
    sheet["notes"] = ""
    for who in ("A", "B"):
        p = D / f"annotator_{who}.csv"
        if p.exists():
            raise SystemExit(f"{p} already exists - refusing to overwrite annotations")
        sheet.to_csv(p, index=False)
    print("wrote annotator_A.csv / annotator_B.csv - annotate independently, 1 = label applies, blank = 0")


def _load(who):
    df = pd.read_csv(D / f"annotator_{who}.csv").set_index("id")
    for c in SHORT + ["other_unfair"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).astype(int)
    return df


def agree():
    a, b = _load("A"), _load("B")
    b = b.loc[a.index]
    rep = {"n": len(a), "kappa": {}}
    for c in SHORT + ["other_unfair"]:
        both0 = (a[c] == 0).all() and (b[c] == 0).all()
        rep["kappa"][c] = None if both0 else round(float(cohen_kappa_score(a[c], b[c])), 3)
    ya, yb = (a[SHORT].sum(axis=1) > 0).astype(int), (b[SHORT].sum(axis=1) > 0).astype(int)
    rep["kappa_binary_unfair"] = round(float(cohen_kappa_score(ya, yb)), 3)
    rep["raw_agreement_all_labels"] = round(float((a[SHORT].values == b[SHORT].values).all(1).mean()), 3)
    dis = (a[SHORT].values != b[SHORT].values).any(1) | (a.other_unfair != b.other_unfair).values
    d = a.loc[dis, ["service", "text"]].copy()
    for c in SHORT + ["other_unfair"]:
        d[f"A_{c}"], d[f"B_{c}"], d[f"final_{c}"] = a.loc[dis, c], b.loc[dis, c], ""
    d.to_csv(D / "disagreements.csv")
    rep["n_disagreements"] = int(dis.sum())
    json.dump(rep, open(D / "agreement.json", "w"), indent=2)
    print(json.dumps(rep, indent=2))


def finalize():
    a = _load("A")
    gold = a[["service", "section", "text"] + SHORT + ["other_unfair", "notes"]].copy()
    p = D / "disagreements.csv"
    if p.exists():
        d = pd.read_csv(p).set_index("id")
        for c in SHORT + ["other_unfair"]:
            col = d[f"final_{c}"]
            if col.isna().any() or (col.astype(str).str.strip() == "").any():
                raise SystemExit(f"disagreements.csv: unresolved final_{c} - adjudicate every row first")
            gold.loc[d.index, c] = col.astype(int)
    gold.reset_index().to_csv(D / "tos2026_gold.csv", index=False)
    print(f"wrote tos2026_gold.csv ({len(gold)} sentences, {int((gold[SHORT].sum(axis=1)>0).sum())} unfair, "
          f"{int(gold.other_unfair.sum())} out-of-taxonomy)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare", "agree", "finalize"])
    ap.add_argument("--target", type=int, default=350)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--data-dir", default=None, help="override data/tos2026 (testing)")
    a = ap.parse_args()
    if a.data_dir:
        from pathlib import Path
        D = Path(a.data_dir)
    {"prepare": lambda: prepare(a.target, a.seed), "agree": agree, "finalize": finalize}[a.cmd]()
