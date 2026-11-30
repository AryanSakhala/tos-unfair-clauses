# Terms of Service [not Termination of your Service]
CS4765/6765 NLP · Group 25 · Sakhala, Suresh

Multi-label detection of potentially unfair clauses in Terms of Service. One sentence in, a set
of up to 8 unfair categories out (UNFAIR-ToS / LexGLUE). **No LLMs**: only compact fine-tuned
encoders (Legal-BERT-small 35M, DistilRoBERTa 82M) and classical baselines. Everything runs on a
laptop CPU, with or without Docker.

- **Results and interpretation:** [FINDINGS.md](FINDINGS.md) (the "accuracy hides the problem" deep dive)
- **Project report (ACL format):** [report/](report/) (`main.tex`, see [report/README.md](report/README.md) to build the PDF)
- **Auto-generated tables and figures:** [results/analysis.md](results/analysis.md), [results/real_world.md](results/real_world.md)

## Results at a glance (UNFAIR-ToS test, CPU-trained)
| model | params | train time (CPU) | LexGLUE µF1 | strict µF1 | strict mF1 | binary F1 |
|---|---|---|---|---|---|---|
| majority "all fair" | – | – | 0.889 | 0.000 | 0.000 | 0.000 |
| TF-IDF + LinearSVC | – | 1 s | 0.948 | 0.735 | 0.747 | 0.805 |
| Legal-BERT-small | 35M | 67 min | 0.956 | 0.771 | 0.790 | 0.824 |
| DistilRoBERTa | 82M | 97 min | **0.958** | **0.787** | **0.805** | **0.838** |

These match published RoBERTa-base (0.958 LexGLUE µF1). On real 2026 ToS, though, the models miss
almost all arbitration machinery, AI-output disclaimers and AI-training clauses. See FINDINGS.md.

## Layout
```
src/
  config.py        labels, model zoo, paths
  data.py          UNFAIR-ToS loader (official splits), probes, ToS-2026 loader
  metrics.py       strict vs LexGLUE micro/macro-F1, binary F1, bootstrap CI, threshold tuning, ECE
  baselines.py     majority, keyword rules, TF-IDF+LinearSVC, TF-IDF+MLP
  run_baselines.py runs all baselines -> results/preds/*.npz
  train.py         fine-tunes an encoder: class-weighted BCE, per-epoch train/dev logging, dev-tuned thresholds
  analysis.py      deep dive -> results/analysis.md, metrics.json, figures/
  predict.py       flag unfair sentences in any ToS text (applies LexGLUE-style normalisation)
  rescore.py       re-score saved models on all eval sets (after annotating ToS-2026, no retraining)
  real_world.py    diagnostic run on current ToS in data/tos2026/raw/*.txt -> results/real_world.md
  tos2026.py       ToS-2026 tooling: split/sample -> 2 annotator sheets -> Cohen's kappa -> gold file
data/probes/       42 hand-written minimal-pair probes (keyword traps, paraphrases, negations, AI-era clauses)
data/tos2026/      empty until the group annotates it (see its README)
scripts/entrypoint.sh  one entry point for local + Docker
```

## Run with Docker (CPU only, no training needed)
The fine-tuned models ship as a GitHub Release (fp16, ~220 MB). `docker compose build` downloads
them into the image and verifies their SHA-256, so the image works out of the box.
```bash
git clone https://github.com/AryanSakhala/tos-unfair-clauses && cd tos-unfair-clauses
```
```bash
docker compose build
```
```bash
docker compose run --rm tos demo
```
```bash
docker compose run --rm tos predict --model distilroberta --text "We may terminate your account at any time without notice."
```
```bash
docker compose run --rm tos predict --file /app/data/tos2026/raw/some_service.txt
```
```bash
docker compose run --rm tos eval
```
| command | what it does | time |
|---|---|---|
| `demo` (default) | flags a sample ToS paragraph with the shipped model | seconds |
| `predict --text/--file` | flags any text (put files in `data/tos2026/raw/`, which is mounted) | seconds |
| `eval` | scores shipped models + baselines on UNFAIR-ToS, probes, ToS-2026 and raw ToS, and regenerates `results/` | ~15 min |
| `tos2026 prepare/agree/finalize` | annotation workflow (see `data/tos2026/README.md`) | – |
| `fast` | **retrains** Legal-BERT-small on the full data within the course's 1-hour limit (baselines + 4 epochs), saved as `legalbert-small-fast`; prints test metrics | ~48 min (measured; test strict mF1 0.78) |
| `all` | **retrains** everything from scratch (both models, all diagnostics) | ~2.5 h |
| `quick` | 8-minute training smoke test, saved as `legalbert-small-quick` | ~8 min |

**Time budget (course limit: 1 hour on a modest laptop, no GPU).** Reproducing every reported number
needs no training: `eval` re-scores the shipped weights in ~15 min. To retrain from scratch inside
the limit, use `fast`. `all` reproduces both full training runs exactly but takes ~2.5 h on CPU.

## Run locally (no Docker)
```bash
python -m venv .venv && .venv/Scripts/pip install torch --index-url https://download.pytorch.org/whl/cpu && .venv/Scripts/pip install -r requirements.txt
```
```bash
.venv/Scripts/python scripts/download_models.py
```
```bash
PYTHON=.venv/Scripts/python bash scripts/entrypoint.sh demo
```
The weights are stored as fp16 and up-cast to fp32 on load. On the UNFAIR-ToS test set this
changed 0 of 12,856 label decisions compared with the fp32 checkpoints.

## Design choices (from the proposal)
- Official LexGLUE splits: train 2006–16 (5,532), dev 2017 (2,275), test 2017 (1,607).
- Class-weighted BCE (`pos_weight = neg/pos`, capped at 30), per-label thresholds tuned on dev,
  and checkpoint selection by dev strict macro-F1.
- Two metric families are reported. They differ a lot here:
  - **LexGLUE** µ/m-F1 adds a 9th "none" label, which makes results comparable to published numbers.
  - **strict** µ/m-F1 uses the 8 unfair labels only, i.e. how well unfair clauses are actually found.
- Binary unfair-vs-fair F1 with bootstrap CIs, aimed at the small ToS-2026 set.
- Output is a reading aid, not legal advice. Categories follow EU consumer law, so they mean
  "potentially unfair".
