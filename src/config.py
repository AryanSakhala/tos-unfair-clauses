"""Shared constants for the UNFAIR-ToS project."""
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parent.parent
RESULTS = Path(os.environ.get("RESULTS_DIR", ROOT / "results"))
MODELS = Path(os.environ.get("MODELS_DIR", ROOT / "models"))
DATA = ROOT / "data"

# Label order as defined by LexGLUE `unfair_tos` (index -> name). Verified at load time
# against the dataset's ClassLabel feature in data.py.
LABELS = [
    "Limitation of liability",
    "Unilateral termination",
    "Unilateral change",
    "Content removal",
    "Contract by using",
    "Choice of law",
    "Jurisdiction",
    "Arbitration",
]
SHORT = ["LTD", "TER", "CH", "CR", "USE", "LAW", "J", "A"]
NUM_LABELS = len(LABELS)

# Compact encoders compared in the proposal (no LLMs).
MODEL_ZOO = {
    "distilroberta": "distilroberta-base",                 # ~82M, general domain
    "legalbert-small": "nlpaueb/legal-bert-small-uncased",  # ~35M, legal domain
}

SEED = 42
