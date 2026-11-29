# CPU-only image: no CUDA, no LLM. The fine-tuned models are downloaded from the GitHub Release at
# build time (fp16, ~220 MB), so `docker compose build` gives a ready-to-use image without training.
FROM python:3.12-slim

ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 \
    HF_HOME=/cache/hf \
    RESULTS_DIR=/app/results MODELS_DIR=/app/models

WORKDIR /app
COPY requirements.txt .
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 \
 && pip install -r requirements.txt

# Pre-trained weights (own layer, cached across code changes). Set --build-arg MODELS_URL=
# to point at another release, or SKIP_MODELS=1 to build an image for training only.
ARG MODELS_URL=https://github.com/AryanSakhala/tos-unfair-clauses/releases/download/models-v1
ARG SKIP_MODELS=0
COPY scripts/download_models.py scripts/models.sha256 scripts/
RUN if [ "$SKIP_MODELS" != "1" ]; then python scripts/download_models.py --url "$MODELS_URL" --dest /app/models; fi

COPY src/ src/
COPY data/ data/
COPY results/ results/
COPY scripts/ scripts/
RUN sed -i 's/\r$//' scripts/*.sh && chmod +x scripts/*.sh

ENTRYPOINT ["scripts/entrypoint.sh"]
CMD ["demo"]
