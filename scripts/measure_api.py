"""Measure the API end to end: /search and /ask latency, and the server's memory (Step 8).

By default (--target local) the script starts the API itself, the same way as
`uv run python -m fidel.api` (this venv's interpreter), on 127.0.0.1:--port, with the per-IP
rate limits turned off for the run (ASK_RATE_PER_MINUTE=0, ASK_RATE_PER_HOUR=0) and LLM replies
cached in a new, empty directory (LLM_CACHE_DIR=data/llm_cache_measure/<time>), so the first
/ask pass really calls the LLM (about --n requests; the daily count stays in
data/llm_cache/usage.json). --reuse-llm-cache uses data/llm_cache instead. Postgres must be up
(`uv run poe db-up`). Memory is the resident set size of the server's process tree (psutil; on
Windows the venv's python.exe is a launcher that starts the interpreter as a child process).
With --target docker it measures an API that is already running (`docker compose up`) and
reads memory from `docker stats`; that is for the VM in Step 12.

Uses 20 questions from the dev split (fixed seed), never the test split. Passes:

1. /search (hybrid, k = 10) for each question;
2. /ask, first time: retrieval + the LLM (an API call, or the LLM disk cache if the question
   was asked before). Requests are spaced --gap seconds apart so the client's free-tier pacing
   (one request per 4.5 s) does not add a wait to the measured latency;
3. /ask again: the in-memory question cache (no retrieval, no LLM);
4. restart the server (local: stop and start the process; docker: `docker compose restart api`),
   then /ask again: retrieval + the LLM disk cache. --no-restart skips this pass.

Latency is measured by the client (wall clock per HTTP request) and also taken from the
response's latency_ms. A 429 from the rate limiter is waited out (Retry-After) and retried;
the wait is not counted. Writes results/api_latency.json and results/api_latency.md.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import platform
import random
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import psutil

from fidel.eval.results import RESULTS_DIR, git_commit
from fidel.evalset.store import EVALSET_DIR, read_jsonl

SEED = 20261218
N_QUESTIONS = 20
GB = 1024**3


def request(method: str, url: str, body: dict | None = None, timeout: float = 120.0):
    """(status, json, client seconds, seconds waited on 429)."""
    data = None if body is None else json.dumps(body).encode("utf-8")
    waited = 0.0
    while True:
        req = urllib.request.Request(
            url, data=data, method=method, headers={"Content-Type": "application/json"}
        )
        started = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as res:
                payload = json.loads(res.read().decode("utf-8"))
                return res.status, payload, time.perf_counter() - started, waited
        except urllib.error.HTTPError as err:
            payload = json.loads(err.read().decode("utf-8") or "{}")
            if err.code == 429:
                wait = float(err.headers.get("Retry-After", "5"))
                print(f"    rate limited: waiting {wait:.0f} s (not counted)")
                time.sleep(wait)
                waited += wait
                continue
            return err.code, payload, time.perf_counter() - started, waited


def stats(values: list[float]) -> dict:
    if not values:
        return {"n": 0, "median_ms": None, "p95_ms": None}
    arr = np.asarray(values) * 1000
    return {
        "n": len(values),
        "median_ms": round(float(np.median(arr)), 1),
        "p95_ms": round(float(np.percentile(arr, 95)), 1),
        "max_ms": round(float(arr.max()), 1),
    }


def server_stats(values: list[float | None]) -> dict:
    return stats([v / 1000 for v in values if v is not None])


class LocalServer:
    """The API as a local process (`python -m fidel.api`), started and stopped by the script."""

    def __init__(self, port: int, log_path: Path, llm_cache_dir: Path | None = None) -> None:
        self.port = port
        self.log_path = log_path
        self.llm_cache_dir = llm_cache_dir
        self.proc: subprocess.Popen | None = None

    def start(self) -> None:
        env = dict(os.environ, ASK_RATE_PER_MINUTE="0", ASK_RATE_PER_HOUR="0")
        if self.llm_cache_dir is not None:
            env["LLM_CACHE_DIR"] = str(self.llm_cache_dir)
        env["PYTHONIOENCODING"] = "utf-8"
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        log = self.log_path.open("ab")
        cmd = [sys.executable, "-m", "fidel.api", "--host", "127.0.0.1", "--port", str(self.port)]
        self.proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
        log.close()

    def stop(self) -> None:
        if self.proc is None:
            return
        try:
            children = psutil.Process(self.proc.pid).children(recursive=True)
        except psutil.Error:
            children = []
        for proc in [*children, psutil.Process(self.proc.pid)]:
            with contextlib.suppress(psutil.Error):
                proc.terminate()
        _, alive = psutil.wait_procs(children, timeout=30)
        for proc in alive:
            with contextlib.suppress(psutil.Error):
                proc.kill()
        try:
            self.proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait(timeout=30)
        self.proc = None

    def memory(self) -> dict | None:
        if self.proc is None or self.proc.poll() is not None:
            return None
        root = psutil.Process(self.proc.pid)
        tree = [root, *root.children(recursive=True)]
        rss = {proc.pid: proc.memory_info().rss for proc in tree}
        total = sum(rss.values())
        return {
            "rss_bytes": total,
            "processes": len(tree),
            "largest_rss_bytes": max(rss.values()),
            "memory": f"{total / GB:.2f} GiB RSS ({len(tree)} processes)",
            "share": f"{total / psutil.virtual_memory().total:.1%} of RAM",
        }


def this_machine() -> str:
    """OS, cores and RAM only: no host name or user details."""
    ram = psutil.virtual_memory().total / GB
    return (
        f"{platform.system()} {platform.release()}, {psutil.cpu_count(logical=False)} cores / "
        f"{psutil.cpu_count()} threads, {ram:.0f} GiB RAM"
    )


def docker_memory(container: str) -> dict | None:
    try:
        out = subprocess.run(
            ["docker", "stats", "--no-stream", "--format", "{{json .}}", container],
            capture_output=True,
            text=True,
            check=True,
            timeout=60,
        ).stdout.strip()
    except (subprocess.SubprocessError, FileNotFoundError):
        return None
    row = json.loads(out.splitlines()[-1])
    return {
        "memory": row.get("MemUsage"),
        "share": f"{row.get('MemPerc')} of Docker's limit",
    }


def image_size(image: str) -> str | None:
    try:
        size = subprocess.run(
            ["docker", "image", "inspect", image, "--format", "{{.Size}}"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (subprocess.SubprocessError, FileNotFoundError):
        return None
    return f"{int(size) / 1e9:.2f} GB ({int(size):,} bytes)"


def wait_healthy(base: str, timeout: float = 300.0, server: LocalServer | None = None) -> float:
    started = time.perf_counter()
    while time.perf_counter() - started < timeout:
        if server is not None and (server.proc is None or server.proc.poll() is not None):
            raise SystemExit(f"API process exited; see {server.log_path}")
        try:
            status, _, _, _ = request("GET", f"{base}/health", timeout=10)
            if status == 200:
                return time.perf_counter() - started
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            pass
        time.sleep(2)
    raise SystemExit(f"API not healthy after {timeout:.0f} s")


def ask_pass(base: str, questions: list[dict], label: str, gap: float = 0.0) -> dict:
    client, server_total, server_retrieve, server_generate = [], [], [], []
    statuses, kinds, reasons = Counter(), Counter(), Counter()
    llm_cached = cached = 0
    models = Counter()
    for i, q in enumerate(questions, start=1):
        if gap and i > 1:
            time.sleep(gap)
        status, body, seconds, _ = request("POST", f"{base}/ask", {"question": q["question"]})
        statuses[status] += 1
        if status != 200:
            print(f"  {label} [{i:2}] HTTP {status}: {body.get('error')}")
            continue
        client.append(seconds)
        lat = body["latency_ms"]
        server_total.append(lat.get("total"))
        server_retrieve.append(lat.get("retrieve"))
        server_generate.append(lat.get("generate"))
        kinds[body["kind"] or body["status"]] += 1
        if body["unavailable_reason"]:
            reasons[body["unavailable_reason"]] += 1
        llm_cached += bool(body["llm_cached"])
        models[body["model"]] += 1
        cached += bool(body["cached"])
        print(
            f"  {label} [{i:2}] {seconds * 1000:7.0f} ms  {body['status']:<11} "
            f"{body['kind'] or body['unavailable_reason']:<15} cache={body['cached']} "
            f"llm_cache={body['llm_cached']}"
        )
    return {
        "client": stats(client),
        "server_total": server_stats(server_total),
        "server_retrieve": server_stats(server_retrieve),
        "server_generate": server_stats(server_generate),
        "http_status": {str(k): v for k, v in statuses.items()},
        "kinds": dict(kinds),
        "unavailable_reasons": dict(reasons),
        "question_cache_hits": cached,
        "llm_disk_cache_hits": llm_cached,
        "models": {str(k): v for k, v in models.items()},
    }


def render(result: dict) -> str:
    m = result["meta"]
    lines = [
        "# API latency and memory",
        "",
        f"Written by `scripts/measure_api.py` on {m['created']} (commit {m['commit']}). "
        "Do not edit by hand.",
        "",
        f"- API: {m['server']} on {m['machine']}.",
        f"- Questions: {m['n_questions']} from the dev split (seed {m['seed']}).",
        f"- /ask settings: top {m['k']} hybrid passages, LLM `{m['llm_model']}`.",
        "- Latency is the client's wall clock per request (median / p95 / max). The per-IP "
        "rate limits were off for the run; first-time /ask requests were spaced "
        f"{m['gap_s']} s apart so the LLM client's own pacing adds no wait. LLM reply cache: "
        f"{m.get('llm_reply_cache', 'shared data/llm_cache')}.",
        "",
        "| endpoint | path | n | median ms | p95 ms | max ms | server median ms |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, label in result["labels"].items():
        r = result["runs"][name]
        c = r["client"]
        s = r.get("server_total") or r.get("server_retrieve") or {}
        lines.append(
            f"| {label[0]} | {label[1]} | {c['n']} | {c['median_ms']} | {c['p95_ms']} | "
            f"{c.get('max_ms')} | {s.get('median_ms')} |"
        )
    lines += ["", "Per /ask run (server-side stages, median ms):", ""]
    lines += [
        "| run | retrieve | generate | replies | LLM disk-cache hits |",
        "| --- | --- | --- | --- | --- |",
    ]
    for name, label in result["labels"].items():
        r = result["runs"][name]
        if "server_generate" not in r:
            continue
        lines.append(
            f"| {label[1]} | {r['server_retrieve']['median_ms']} | "
            f"{r['server_generate']['median_ms']} | "
            f"{', '.join(f'{k} {v}' for k, v in r['kinds'].items())} | "
            f"{r['llm_disk_cache_hits']} |"
        )
    lines += [
        "",
        f"## Memory ({m['memory_source']})",
        "",
        "| when | memory | share |",
        "| --- | --- | --- |",
    ]
    for when, mem in result["memory"].items():
        if mem:
            lines.append(f"| {when} | {mem['memory']} | {mem['share']} |")
    lines.append("")
    if result.get("start_to_healthy_s") is not None:
        lines.append(
            f"Start to healthy (model, BM25 index and database check): "
            f"{result['start_to_healthy_s']:.0f} s."
        )
    if result.get("restart_to_healthy_s") is not None:
        lines.append(f"Restart to healthy: {result['restart_to_healthy_s']:.0f} s.")
    lines += [
        "",
        "The first /ask pass calls the LLM for questions it has not seen, so its latency "
        "depends on the free-tier API; a repeated question is served from memory, and after a "
        "restart the LLM disk cache answers without an API call.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--target", choices=("local", "docker"), default="local")
    parser.add_argument("--port", type=int, default=8011, help="local: port to start the API on")
    parser.add_argument("--base", default=None, help="docker: API URL (default :8000)")
    parser.add_argument("--container", default="fidel-api-1", help="docker: container name")
    parser.add_argument("--image", default="fidel-api:local", help="docker: image name")
    parser.add_argument("--n", type=int, default=N_QUESTIONS)
    parser.add_argument("--gap", type=float, default=5.0, help="seconds between first /asks")
    parser.add_argument("--no-restart", action="store_true", help="skip the disk-cache pass")
    parser.add_argument(
        "--reuse-llm-cache", action="store_true", help="local: use data/llm_cache for replies"
    )
    parser.add_argument("--machine", default=None)
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()

    dev = [
        r
        for r in read_jsonl(EVALSET_DIR / "reviewed.jsonl")
        if r["status"] == "accepted" and r["split"] == "dev"
    ]
    dev.sort(key=lambda r: r["id"])
    questions = random.Random(SEED).sample(dev, min(args.n, len(dev)))

    local = args.target == "local"
    if local:
        base = f"http://127.0.0.1:{args.port}"
        llm_cache = None
        if not args.reuse_llm_cache:
            stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
            llm_cache = Path("data") / "llm_cache_measure" / stamp
        server = LocalServer(
            args.port, Path("data") / "logs" / "measure_api_server.log", llm_cache_dir=llm_cache
        )
        server_desc = "`python -m fidel.api` (local process, this repo's venv)"
        memory_source = "resident set size of the server's process tree, psutil"
        machine = args.machine or this_machine()
    else:
        base = args.base or "http://127.0.0.1:8000"
        server = None
        llm_cache = None
        size = image_size(args.image)
        server_desc = f"`docker compose up`, image `{args.image}` ({size})"
        memory_source = "`docker stats`, api container"
        machine = args.machine or f"the Docker host ({this_machine()})"

    def memory_now() -> dict | None:
        return server.memory() if server else docker_memory(args.container)

    print(f"{len(questions)} dev questions; API at {base} ({args.target})")
    start_s = None
    if server:
        server.start()
        start_s = wait_healthy(base, server=server)
        print(f"started and healthy in {start_s:.0f} s")
    else:
        wait_healthy(base)

    try:
        memory = {"idle after startup": memory_now()}
        _, health, _, _ = request("GET", f"{base}/health")
        print(f"health: {health['status']}")

        runs, labels = {}, {}
        search_times, search_server = [], []
        for q in questions:
            url = f"{base}/search?" + urllib.parse.urlencode({"q": q["question"], "k": 10})
            status, body, seconds, _ = request("GET", url)
            if status == 200:
                search_times.append(seconds)
                search_server.append(body["latency_ms"]["retrieve"])
        runs["search"] = {
            "client": stats(search_times),
            "server_retrieve": server_stats(search_server),
        }
        labels["search"] = ("GET /search", "hybrid, k = 10")
        print(f"/search: {runs['search']['client']}")

        runs["ask_first"] = ask_pass(base, questions, "first ", gap=args.gap)
        labels["ask_first"] = ("POST /ask", "first time (retrieval + LLM)")
        runs["ask_repeat"] = ask_pass(base, questions, "repeat")
        labels["ask_repeat"] = ("POST /ask", "repeated (question cache)")
        memory["after /search and /ask"] = memory_now()

        restart_s = None
        if not args.no_restart:
            print("Restarting the API ...")
            if server:
                server.stop()
                server.start()
                restart_s = wait_healthy(base, server=server)
            else:
                subprocess.run(["docker", "compose", "restart", "api"], check=True)
                restart_s = wait_healthy(base)
            runs["ask_disk"] = ask_pass(base, questions, "disk  ")
            labels["ask_disk"] = ("POST /ask", "after restart (retrieval + LLM disk cache)")
            memory["after restart and /ask"] = memory_now()
    finally:
        if server:
            server.stop()

    first = runs["ask_first"]
    result = {
        "meta": {
            "created": datetime.now(UTC).date().isoformat(),
            "commit": git_commit(),
            "target": args.target,
            "server": server_desc,
            "machine": machine,
            "memory_source": memory_source,
            "n_questions": len(questions),
            "seed": SEED,
            "question_ids": [q["id"] for q in questions],
            "k": 5,
            "gap_s": args.gap,
            "rate_limits": "off for the run" if local else "as configured",
            "llm_reply_cache": "new, empty directory" if llm_cache else "shared data/llm_cache",
            "llm_model": ", ".join(first["models"]) or None,
        },
        "labels": labels,
        "runs": runs,
        "memory": memory,
        "start_to_healthy_s": start_s,
        "restart_to_healthy_s": restart_s,
    }
    result["meta"]["llm_requests_first_pass"] = (
        first["client"]["n"]
        - first["llm_disk_cache_hits"]
        - sum(first["unavailable_reasons"].values())
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "api_latency.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    (args.out_dir / "api_latency.md").write_text(render(result), encoding="utf-8", newline="\n")
    print(f"Wrote {args.out_dir / 'api_latency.md'} and .json")


if __name__ == "__main__":
    main()
