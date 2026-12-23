"""Deploy a release tag to the VM over SSH (deploy/README.md, "Update").

    uv run poe deploy v0.2.0 --host fidel@<name>.<region>.cloudapp.azure.com
    uv run poe deploy v0.2.0 --host ... --bundle-only   # copy the files, run nothing
    uv run poe deploy v0.2.0 --host ... --dry-run       # print the commands only

1. Pack docker-compose.prod.yml and deploy/ exactly as they are at the tag (git archive), so
   the VM gets the files that belong to the images of that tag.
2. Copy the bundle to the VM (scp) and unpack it in /opt/fidel. .env, data/ and backups/ are
   not in the bundle and are never touched.
3. Unless --bundle-only: run `bash deploy/update.sh <tag>` there (backup, pull, migrate,
   restart; see that script).

Needs git, ssh and scp on PATH (Windows 10/11 ship OpenSSH). The images must already be on
GHCR: push the tag first and wait for the "Release images" workflow to pass.
"""

from __future__ import annotations

import argparse
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TAG = re.compile(r"^v\d+\.\d+\.\d+$")
BUNDLE_PATHS = ("docker-compose.prod.yml", "deploy")
REMOTE_DIR = "/opt/fidel"


def check_tag(tag: str) -> str:
    if not TAG.match(tag):
        raise SystemExit(f"{tag!r} is not a release tag like v0.1.0 (never latest)")
    return tag


def bundle_name(tag: str) -> str:
    return f"fidel-deploy-{tag}.tar.gz"


def commands(
    tag: str, host: str, bundle: Path, remote_dir: str = REMOTE_DIR, bundle_only: bool = False
) -> list[list[str]]:
    """The commands to run, in order (argument lists, no shell on this side)."""
    check_tag(tag)
    if not host or host.startswith("-") or any(c.isspace() for c in host):
        raise SystemExit(f"bad --host {host!r}; expected user@host")
    remote_bundle = f"/tmp/{bundle_name(tag)}"
    steps = [
        ["git", "archive", "--format=tar.gz", "-o", str(bundle), tag, *BUNDLE_PATHS],
        ["scp", str(bundle), f"{host}:{remote_bundle}"],
    ]
    remote = (
        f"cd {shlex.quote(remote_dir)} && tar -xzf {shlex.quote(remote_bundle)} "
        f"&& rm -f {shlex.quote(remote_bundle)}"
    )
    if not bundle_only:
        remote += f" && bash deploy/update.sh {shlex.quote(tag)}"
    steps.append(["ssh", host, remote])
    return steps


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("tag", help="release tag, e.g. v0.1.0")
    parser.add_argument(
        "--host", default=os.environ.get("FIDEL_SSH"), help="user@host (or FIDEL_SSH)"
    )
    parser.add_argument("--dir", default=REMOTE_DIR, help=f"app directory (default {REMOTE_DIR})")
    parser.add_argument("--bundle-only", action="store_true", help="copy the files, run nothing")
    parser.add_argument("--dry-run", action="store_true", help="print the commands only")
    args = parser.parse_args()
    if not args.host:
        raise SystemExit("give --host user@host (or set FIDEL_SSH)")

    tag = check_tag(args.tag)
    if subprocess.run(["git", "rev-parse", "-q", "--verify", f"refs/tags/{tag}"],
                      cwd=ROOT, capture_output=True).returncode != 0:  # fmt: skip
        raise SystemExit(f"no local tag {tag}: git fetch --tags, or tag the release first")

    bundle = ROOT / "dist" / bundle_name(tag)
    bundle.parent.mkdir(exist_ok=True)
    for cmd in commands(tag, args.host, bundle, args.dir, args.bundle_only):
        print("+", shlex.join(cmd), flush=True)
        if not args.dry_run:
            subprocess.run(cmd, cwd=ROOT, check=True)
    if not args.dry_run:
        bundle.unlink(missing_ok=True)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        sys.exit(exc.returncode)
