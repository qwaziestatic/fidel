"""Self-check of the API image, run with no network and no database (CI, Step 8):

    docker run --rm --network none fidel-api:ci python /app/docker/check_image.py

Checks that the container runs as a non-root user, has a CPU-only torch, is set to offline
Hugging Face mode, loads the pinned embedding model from the image alone and encodes a
sentence, that the API app imports, and that the SQL migrations are in the image. Prints one
line per check; exits non-zero on a failure.
"""

from __future__ import annotations

import os
import sys
import time


def main() -> int:
    failures = []

    def check(name: str, ok: bool, detail: str) -> None:
        print(f"{'ok  ' if ok else 'FAIL'} {name}: {detail}")
        if not ok:
            failures.append(name)

    uid = os.getuid()
    check("non-root user", uid != 0, f"uid {uid}")

    import torch

    cpu_only = torch.__version__.endswith("+cpu") and torch.version.cuda is None
    check("CPU-only torch", cpu_only, f"torch {torch.__version__}, cuda {torch.version.cuda}")

    flag = os.environ.get("HF_HUB_OFFLINE")
    check("offline Hugging Face mode", flag == "1", f"HF_HUB_OFFLINE={flag}")

    model_id, revision = os.environ["EMBED_MODEL"], os.environ["EMBED_REVISION"]
    started = time.perf_counter()
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_id, revision=revision, device="cpu")
    vector = model.encode(["ዓባይ ወንዝ የት ይጀምራል?"], normalize_embeddings=True)
    seconds = time.perf_counter() - started
    check(
        "model loads offline",
        vector.shape == (1, 768),
        f"{model_id}@{revision[:12]}, vector {tuple(vector.shape)}, {seconds:.1f} s",
    )

    from fidel.api.app import create_app  # noqa: F401  (imports cleanly, no database needed)

    check("API imports", True, "fidel.api.app")

    # Migrations ship in the image (python -m fidel.db.migrate reads /app/migrations).
    from fidel.db.migrate import MIGRATIONS_DIR, migration_files

    files = migration_files()
    check(
        "migrations bundled",
        str(MIGRATIONS_DIR) == "/app/migrations" and len(files) >= 2,
        f"{MIGRATIONS_DIR}: {', '.join(f.name for f in files)}",
    )
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
