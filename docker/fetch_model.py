"""Put the embedding model's pinned revision into the image's Hugging Face cache (build time).

Source, in order:
1. /hf_model: an optional build context holding a local Hugging Face cache of this model
   (the folder models--<org>--<name>). Docker Compose sets it from HF_MODEL_DIR; without it
   the folder is empty. This avoids a 425 MB download on a slow connection.
2. Otherwise the Hugging Face Hub, at the pinned revision.

Either way the weights must match EMBED_SHA256 (the Hub's LFS hash for that revision), and the
model must then load with HF_HUB_OFFLINE=1, as it will at run time. Any mismatch fails the
build.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import sys
from pathlib import Path

MODEL = os.environ["EMBED_MODEL"]
REVISION = os.environ["EMBED_REVISION"]
SHA256 = os.environ["EMBED_SHA256"]
FILES = (
    "config.json",
    "config_sentence_transformers.json",
    "modules.json",
    "sentence_bert_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "model.safetensors",
    "1_Pooling/config.json",
)
LOCAL = Path("/hf_model") / "snapshots" / REVISION
HUB = Path(os.environ["HF_HOME"]) / "hub"
TARGET = HUB / f"models--{MODEL.replace('/', '--')}" / "snapshots" / REVISION


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    if all((LOCAL / name).is_file() for name in FILES):
        print(f"copying {MODEL}@{REVISION[:12]} from the local cache (build context hf_model)")
        for name in FILES:
            dest = TARGET / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(LOCAL / name, dest)  # follows symlinks into blobs/
    else:
        print(f"downloading {MODEL}@{REVISION[:12]} from the Hugging Face Hub")
        from huggingface_hub import snapshot_download

        snapshot_download(MODEL, revision=REVISION, allow_patterns=list(FILES))

    got = sha256(TARGET / "model.safetensors")
    if got != SHA256:
        sys.exit(f"model.safetensors sha256 {got} != expected {SHA256}")
    print(f"model.safetensors sha256 ok ({got[:12]})")

    os.environ["HF_HUB_OFFLINE"] = "1"
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(MODEL, revision=REVISION, device="cpu")
    dim = model.get_sentence_embedding_dimension()
    print(f"loads offline: dim {dim}, max_seq_length {model.max_seq_length}")


if __name__ == "__main__":
    main()
