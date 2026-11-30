#!/usr/bin/env bash
# Single entry point for local runs and the Docker image.
#   all        baselines + both transformers + analysis (≈2–3 h on a laptop CPU)
#   fast       full-data retrain that fits the course's 1-hour limit: baselines + Legal-BERT-small
#              (4 epochs, no per-epoch train-set scoring), saved as legalbert-small-fast (≈45 min CPU)
#   quick      smoke test: baselines + 1 epoch of Legal-BERT-small on 800 sentences + analysis (≈8 min)
#   baselines | train <model> [args] | rescore | analyze | realworld | predict [args] | tos2026 <prepare|agree|finalize>
set -euo pipefail
cd "$(dirname "$0")/../src"
PY=${PYTHON:-python}
export PYTHONWARNINGS=ignore HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false

cmd=${1:-demo}; shift || true
case "$cmd" in
  all)
    $PY run_baselines.py
    $PY train.py --model legalbert-small --epochs "${LEGALBERT_EPOCHS:-5}" --lr 5e-5
    $PY train.py --model distilroberta  --epochs "${DISTILROBERTA_EPOCHS:-4}" --lr 3e-5
    $PY analysis.py
    if ls ../data/tos2026/raw/*.txt >/dev/null 2>&1; then $PY real_world.py; fi ;;
  fast)
    $PY run_baselines.py
    $PY train.py --model legalbert-small --epochs 4 --lr 5e-5 --no-train-eval --tag fast ;;
  quick)
    $PY train.py --model legalbert-small --epochs 1 --limit 800 --lr 5e-5 --tag quick ;;
  eval)
    $PY rescore.py
    $PY run_baselines.py
    $PY analysis.py
    if ls ../data/tos2026/raw/*.txt >/dev/null 2>&1; then $PY real_world.py; fi ;;
  demo)
    $PY predict.py --model "${MODEL:-legalbert-small}" --text "${*:-Welcome to our app. By using the Service you agree to these Terms. We may terminate your account at any time without notice. You must be 13 or older to sign up. Any dispute will be resolved by binding arbitration. THESE TERMS ARE GOVERNED BY THE LAWS OF CALIFORNIA. We use cookies to remember your language.}" ;;
  baselines) $PY run_baselines.py ;;
  train)     $PY train.py --model "$@" ;;
  analyze)   $PY analysis.py ;;
  rescore)   $PY rescore.py "$@" ;;
  realworld) $PY real_world.py ;;
  predict)   $PY predict.py "$@" ;;
  tos2026)   $PY tos2026.py "$@" ;;
  *) echo "unknown command: $cmd"; exit 1 ;;
esac
