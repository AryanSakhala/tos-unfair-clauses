"""Download the pre-trained, fine-tuned models from the GitHub Release so nobody has to retrain.

    python scripts/download_models.py               # -> models/legalbert-small, models/distilroberta
    python scripts/download_models.py --dest /app/models

Weights are stored as fp16 safetensors (half the size). The loaders up-cast to fp32, and on the
UNFAIR-ToS test set this changed 0 of 12,856 label decisions. Every archive is checked against
scripts/models.sha256.
"""
import argparse
import hashlib
import io
import os
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_URL = "https://github.com/AryanSakhala/tos-unfair-clauses/releases/download/models-v1"
MODELS = ["legalbert-small", "distilroberta"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=os.environ.get("MODELS_URL", DEFAULT_URL))
    ap.add_argument("--dest", default=os.environ.get("MODELS_DIR", ROOT / "models"))
    ap.add_argument("--models", nargs="*", default=MODELS)
    a = ap.parse_args()
    sums = {}
    for line in (ROOT / "scripts" / "models.sha256").read_text().splitlines():
        if line.strip():
            digest, name = line.split()
            sums[name.lstrip("*")] = digest
    dest = Path(a.dest)
    dest.mkdir(parents=True, exist_ok=True)
    for m in a.models:
        if (dest / m / "model.safetensors").exists():
            print(f"{m}: already present, skipping")
            continue
        fn = f"{m}.tar.gz"
        print(f"downloading {a.url}/{fn} ...", flush=True)
        blob = urllib.request.urlopen(f"{a.url}/{fn}", timeout=600).read()
        digest = hashlib.sha256(blob).hexdigest()
        if digest != sums[fn]:
            raise SystemExit(f"{fn}: sha256 mismatch ({digest} != {sums[fn]})")
        with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tf:
            for member in tf.getmembers():  # refuse path traversal
                if member.name.startswith(("/", "..")) or ".." in Path(member.name).parts:
                    raise SystemExit(f"unsafe path in archive: {member.name}")
            tf.extractall(dest)
        print(f"{m}: {len(blob)/1e6:.0f} MB, sha256 ok -> {dest/m}")


if __name__ == "__main__":
    main()
