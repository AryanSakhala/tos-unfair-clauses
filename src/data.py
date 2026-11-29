"""Data loading: UNFAIR-ToS (LexGLUE) and the hand-annotated ToS-2026 CSV."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from config import LABELS, NUM_LABELS, SHORT, DATA


def _to_multihot(label_lists) -> np.ndarray:
    y = np.zeros((len(label_lists), NUM_LABELS), dtype=np.int64)
    for i, labs in enumerate(label_lists):
        for j in labs:
            y[i, j] = 1
    return y


def load_unfair_tos() -> dict[str, tuple[list[str], np.ndarray]]:
    """Return {split: (texts, Y)} using the official LexGLUE splits."""
    from datasets import load_dataset

    ds = load_dataset("coastalcph/lex_glue", "unfair_tos")
    names = ds["train"].features["labels"].feature.names
    # Guard against silent label-order drift.
    norm = lambda s: s.lower().replace("_", " ").strip()
    assert [norm(n) for n in names] == [norm(n) for n in LABELS], names
    out = {}
    for split in ("train", "validation", "test"):
        texts = [t.strip() for t in ds[split]["text"]]
        out[split] = (texts, _to_multihot(ds[split]["labels"]))
    return out


def lexglue_normalize(t: str) -> str:
    """Make raw ToS text look like LexGLUE's UNFAIR-ToS text: lowercased, PTB-tokenised
    (`` quotes '' , spaced punctuation, "ca n't"). Training data is 100% in this format, so
    raw cased text (incl. ALL-CAPS liability sections) is out-of-distribution without it."""
    t = (t.replace("“", '"').replace("”", '"').replace("’", "'")
          .replace("‘", "'").replace("​", ""))
    t = re.sub(r"(\w)n't\b", r"\1 n't", t, flags=re.I)
    t = re.sub(r"(\w)'(s|re|ve|ll|d|m)\b", r"\1 '\2", t, flags=re.I)
    t = re.sub(r"([,;:()\[\]!?])", r" \1 ", t)
    t = re.sub(r'(^|\s)"', r"\1`` ", t).replace('"', " ''")
    t = re.sub(r"\.(\s|$)", r" .\1", t)
    return re.sub(r"\s+", " ", t).strip().lower()


def load_probes(path: Path | None = None) -> tuple[pd.DataFrame, np.ndarray]:
    """Hand-written diagnostic minimal pairs (see data/probes/README.md)."""
    df = pd.read_csv(path or DATA / "probes" / "probes.csv")
    labs = df["labels"].fillna("").astype(str)
    Y = np.zeros((len(df), NUM_LABELS), dtype=int)
    for i, s in enumerate(labs):
        for code in filter(None, (c.strip() for c in s.split("|"))):
            Y[i, SHORT.index(code)] = 1
    return df, Y


def all_eval_sets(unfair: dict) -> dict[str, tuple[list[str], np.ndarray]]:
    """Every set we score models on: train/dev/test, probes, and ToS-2026 if annotated.

    Raw-text sets are scored twice: normalised to the LexGLUE format (the default name) and
    as-is (`*_raw`), so the analysis can measure the input-format mismatch."""
    sets = {"train": unfair["train"], "dev": unfair["validation"], "test": unfair["test"]}
    pdf, pY = load_probes()
    raw = {"probes": (pdf["text"].tolist(), pY)}
    t = load_tos2026()
    if t is not None:
        raw["tos2026"] = (t[0]["text"].astype(str).tolist(), t[1])
    for k, (x, y) in raw.items():
        sets[k] = ([lexglue_normalize(s) for s in x], y)
        sets[f"{k}_raw"] = (x, y)
    return sets


def load_tos2026(path: Path | None = None) -> tuple[pd.DataFrame, np.ndarray] | None:
    """Load the adjudicated ToS-2026 file (columns: id, service, text, one 0/1 column per SHORT code).

    Returns None if the file does not exist yet.
    """
    path = Path(path or DATA / "tos2026" / "tos2026_gold.csv")
    if not path.exists():
        return None
    df = pd.read_csv(path)
    missing = [c for c in ["id", "text", *SHORT] if c not in df.columns]
    if missing:
        raise ValueError(f"{path} missing columns {missing}")
    Y = df[SHORT].fillna(0).astype(int).to_numpy()
    return df, Y
