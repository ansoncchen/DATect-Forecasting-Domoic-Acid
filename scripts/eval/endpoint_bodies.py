"""
Response bodies of the API's slow or chart endpoints, hashed for a before/after gate.

Starts the API from ``--repo`` with uvicorn on a free local port, requests each site's
forecast for two weeks and the Data explorer's charts, and records the sha256 of each
body without the fields that only say where it was served from. Two runs, e.g. an older
commit's API and this one's reading the store, pass the gate when every hash matches
(``--compare-to``). Both commits must return the same response fields: one that adds or
drops a field (as when ``graphs`` and ``ensemble`` left the forecast) changes the hash of
every such body. Bodies are also written gzipped for inspecting a mismatch.

Usage:
    python scripts/eval/endpoint_bodies.py \
        --repo /path/to/old-checkout --out results/store/bodies_before.json
    DATECT_PRECOMPUTED_DIR=$LAKE/gold python scripts/eval/endpoint_bodies.py --repo . \
        --out results/store/bodies_after.json --compare-to results/store/bodies_before.json
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import socket
import subprocess
import sys
import time

import pandas as pd
import requests

# Requests to the local API must not go through a proxy: Hyak compute nodes set
# http_proxy, and its no_proxy lists localhost but not 127.0.0.1 (the proxy answers 503)
HTTP = requests.Session()
HTTP.trust_env = False

# Where a body says it was served from: excluded from the hash
SERVING_FIELDS = {"source", "model_version"}
WEEKS = ("2019-06-03", "2023-12-25")  # Mondays, so a store holds them


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _wait_healthy(url: str, proc: subprocess.Popen, timeout: float) -> float:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"API exited with code {proc.returncode}")
        try:
            if HTTP.get(url + "/health", timeout=2).ok:
                return time.perf_counter() - t0
        except requests.RequestException:
            pass
        time.sleep(0.2)
    raise TimeoutError("API did not become healthy")


def _git_sha(repo: str) -> str:
    """HEAD, or the REVISION file of a ``git archive`` copy."""
    sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo,
                         capture_output=True, text=True).stdout.strip()
    revision = os.path.join(repo, "REVISION")
    if not sha and os.path.exists(revision):
        with open(revision) as f:
            sha = f.read().strip()
    return sha


def body_sha256(body: dict) -> str:
    rest = {k: v for k, v in body.items() if k not in SERVING_FIELDS}
    return hashlib.sha256(json.dumps(rest, sort_keys=True).encode()).hexdigest()


def requests_for(repo: str) -> list[tuple[str, str, str, dict | None]]:
    """(name, method, path, json body) for every request compared."""
    sites = sorted(pd.read_parquet(os.path.join(repo, "data", "processed", "final_output.parquet"),
                                   columns=["site"])["site"].unique())
    out = [(f"forecast/{s}/{day}", "POST", "/api/forecast/enhanced", {"site": s, "date": day})
           for s in sites for day in WEEKS]
    out += [("waterfall", "GET", "/api/visualizations/waterfall", None)]
    out += [(f"comparison/{s}", "GET", f"/api/visualizations/comparison/{s}", None) for s in sites]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--repo", default=".")
    parser.add_argument("--out", required=True)
    parser.add_argument("--compare-to", help="earlier output JSON")
    args = parser.parse_args()
    repo = os.path.abspath(args.repo)

    port = _free_port()
    url = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "backend.api:app", "--host", "127.0.0.1",
         "--port", str(port), "--log-level", "warning"],
        cwd=repo, env=dict(os.environ, PYTHONPATH=repo))
    rows, bodies = [], {}
    try:
        _wait_healthy(url, proc, timeout=300)
        for name, method, path, payload in requests_for(repo):
            t0 = time.perf_counter()
            r = HTTP.request(method, url + path, json=payload, timeout=3600)
            seconds = time.perf_counter() - t0
            body = r.json()
            bodies[name] = body
            rows.append({"name": name, "status": r.status_code, "seconds": seconds,
                         "success": body.get("success"),
                         "served_from": {k: body[k] for k in SERVING_FIELDS if k in body},
                         "body_sha256": body_sha256(body)})
            print(f"{name:40s} {r.status_code} {seconds:7.2f}s {rows[-1]['body_sha256'][:12]}", flush=True)
    finally:
        proc.terminate()
        proc.wait(timeout=30)

    result = {"repo_sha": _git_sha(repo), "requests": rows}
    if args.compare_to:
        with open(args.compare_to) as f:
            earlier = {r["name"]: r["body_sha256"] for r in json.load(f)["requests"]}
        same = [r["name"] for r in rows if earlier.get(r["name"]) == r["body_sha256"]]
        result["compared_to"] = {"file": args.compare_to, "identical": len(same), "n": len(rows),
                                 "different": [r["name"] for r in rows if r["name"] not in same]}
        print(f"identical to {args.compare_to}: {len(same)}/{len(rows)}")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2, default=str)
    with gzip.open(args.out.replace(".json", ".bodies.json.gz"), "wt") as f:
        json.dump(bodies, f, default=str)


if __name__ == "__main__":
    main()
