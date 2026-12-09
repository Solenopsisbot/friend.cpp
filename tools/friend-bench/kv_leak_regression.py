#!/usr/bin/env python3
"""Regression test for the continuous-batching KV page leak at 32K context.

Starts (or connects to) a friend.cpp server with --parallelrequests 4,
--paralleltotalcontext 32768, and the tiered prompt cache ON (--cache-ram 2048),
then runs at least 500 batched generations (4 concurrent workers, mixing plain,
steer_from dose changes, and /api/extra/score calls) with enough unique prompt
blocks to wrap the page table capacity several times over.

Fails if any request returns an error / stopreason -2, if any KV page stalls
occur, or if pages fail to evict cleanly once capacity is reached.

Usage:
    python3 tools/friend-bench/kv_leak_regression.py \
        --model ~/models/Meta-Llama-3-8B.Q8_0.gguf --port 5528 --count 520
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SPEAKERS = ["Kiko", "Amelia", "Ava", "Sadie", "June"]
LINES = [
    "wait did you leave the kettle on again before heading out",
    "no i turned it off right before grabbing my jacket from the hook",
    "the express train is delayed ten minutes because of signal work",
    "still meeting at the bookshop after work then noodles down the street",
    "check behind the umbrella stand that is where the glove ended up",
    "i brought the paperback you wanted to borrow so remind me later",
    "do not skip lunch remember how grumpy you got last week",
    "fingers crossed the rain clears up before six o clock tonight",
]


def post(url: str, path: str, body: dict, timeout: float = 120.0) -> dict:
    req = urllib.request.Request(
        url + path,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def get_metrics(url: str) -> dict[str, float]:
    with urllib.request.urlopen(url + "/metrics", timeout=30) as r:
        text = r.read().decode()
    out: dict[str, float] = {}
    for line in text.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        parts = line.split()
        if len(parts) == 2:
            try:
                out[parts[0]] = float(parts[1])
            except ValueError:
                pass
    return out


def make_prompt(idx: int, target_words: int = 380) -> str:
    # Unique opening ensures every generation creates fresh logical KV blocks
    # (380 words ~= 480-550 tokens ~= 32+ pages per generation; 520 gens > 16K pages
    # vs 8224 page capacity at 32K context, guaranteeing multiple full evictions).
    rng = random.Random(10000 + idx)
    parts = [f"[chat-turn-{idx:04d}-uid-{rng.randint(100000, 999999)}]\r"]
    words = 0
    line_i = 0
    while words < target_words:
        who = SPEAKERS[(idx + line_i) % len(SPEAKERS)]
        msg = rng.choice(LINES)
        parts.append(f"{who}: {msg} ({idx}-{line_i})\r")
        words += len(msg.split()) + 2
        line_i += 1
    parts.append(f"{SPEAKERS[idx % len(SPEAKERS)]}:")
    return "".join(parts)


def run_test(url: str, count: int, workers: int, score_every: int, layer0: int, max_ch: int) -> dict:
    m0 = get_metrics(url)
    cap = m0.get("friend_batch_kv_pages_capacity", 0)
    print(f"Initial: capacity={cap:.0f}, used={m0.get('friend_batch_kv_pages_used', 0):.0f}", flush=True)

    # Establish unsteered reference output on a fixed prompt for cache-safety check
    check_prompt = make_prompt(999999, target_words=120)
    ref_resp = post(url, "/v1/completions", {
        "prompt": check_prompt, "max_tokens": 16, "temperature": 0.0,
        "top_k": 1, "seed": 1, "rep_pen": 1.0, "cache_salt": "leak-ref",
    })
    ref_text = ref_resp["choices"][0]["text"]
    assert ref_resp["choices"][0].get("finish_reason") != "error", ref_resp

    errors = []
    score_ok = 0
    t0 = time.perf_counter()

    def do_one(i: int) -> None:
        nonlocal score_ok
        prompt = make_prompt(i)
        body: dict = {
            "prompt": prompt,
            "max_tokens": 8,
            "temperature": 0.0,
            "top_k": 1,
            "seed": 1,
            "rep_pen": 1.0,
            "stop": ["\r"],
        }
        # Mix plain and steer_from requests with changing neuron doses
        if i % 2 == 1:
            dose = 0.5 + (i % 7) * 0.4
            body["neurons"] = {f"{layer0 + (k % 2)}:{(k * 97) % max_ch}": dose for k in range(4)}
            body["steer_from"] = "completion"
        resp = post(url, "/v1/completions", body)
        ch = resp["choices"][0]
        if ch.get("finish_reason") == "error" or "error" in resp:
            raise RuntimeError(f"gen {i} failed: {resp}")

        if score_every > 0 and i > 0 and i % score_every == 0:
            sc = post(url, "/api/extra/score", {
                "prompt": prompt.rsplit(":", 1)[0] + "\r",
                "continuations": ["Kiko:", "Amelia:", "June:"],
            })
            if "error" in sc or len(sc.get("results", [])) != 3:
                raise RuntimeError(f"score at {i} failed: {sc}")
            score_ok += 1

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(do_one, i) for i in range(count)]
        done = 0
        for fut in concurrent.futures.as_completed(futs):
            try:
                fut.result()
            except Exception as exc:
                errors.append(str(exc))
                if len(errors) >= 5:
                    break
            done += 1
            if done % 100 == 0 or done == count:
                m = get_metrics(url)
                print(
                    f"  {done}/{count} ({time.perf_counter()-t0:.1f}s): "
                    f"used={m.get('friend_batch_kv_pages_used', 0):.0f}/{cap:.0f} "
                    f"evictions={m.get('friend_batch_kv_page_evictions_total', 0):.0f} "
                    f"stalls={m.get('friend_batch_kv_page_stalls_total', 0):.0f} "
                    f"failed={m.get('friend_batch_requests_failed_total', 0):.0f}",
                    flush=True,
                )

    # Verify cache-safety / server health after the 500+ run
    after_resp = post(url, "/v1/completions", {
        "prompt": check_prompt, "max_tokens": 16, "temperature": 0.0,
        "top_k": 1, "seed": 1, "rep_pen": 1.0, "cache_salt": "leak-ref",
    })
    after_text = after_resp["choices"][0]["text"]
    m1 = get_metrics(url)
    elapsed = time.perf_counter() - t0

    summary = {
        "count": count,
        "workers": workers,
        "scores_ok": score_ok,
        "elapsed_s": round(elapsed, 2),
        "errors": errors,
        "ref_match_after": after_text == ref_text,
        "pages_capacity": m1.get("friend_batch_kv_pages_capacity", 0),
        "pages_used": m1.get("friend_batch_kv_pages_used", 0),
        "page_evictions": m1.get("friend_batch_kv_page_evictions_total", 0),
        "page_stalls": m1.get("friend_batch_kv_page_stalls_total", 0),
        "requests_failed": m1.get("friend_batch_requests_failed_total", 0),
        "requests_completed": m1.get("friend_batch_requests_completed_total", 0),
    }
    print("Summary:", json.dumps(summary, indent=2), flush=True)
    assert not errors, f"Request failures: {errors[:5]}"
    assert summary["requests_failed"] == 0, f"Failed requests: {summary['requests_failed']}"
    assert summary["page_stalls"] == 0, f"KV page stalls occurred: {summary['page_stalls']}"
    assert summary["page_evictions"] > 0, f"Expected page evictions > 0 (did not exercise wrap-around)"
    assert summary["ref_match_after"], "Reference output changed after 500-gen stress run!"
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", default="", help="Use an already-running server instead of launching one")
    ap.add_argument("--model", default="", help="GGUF path to launch a temporary server on --port")
    ap.add_argument("--port", type=int, default=5528)
    ap.add_argument("--count", type=int, default=520)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--score-every", type=int, default=25)
    ap.add_argument("--cache-ram", type=int, default=2048)
    ap.add_argument("--layer0", type=int, default=8)
    ap.add_argument("--max-ch", type=int, default=1500)
    ap.add_argument("--extra-arg", action="append", default=[])
    ap.add_argument("--log", default="")
    args = ap.parse_args()

    if args.url:
        run_test(args.url, args.count, args.workers, args.score_every, args.layer0, args.max_ch)
        return

    if not args.model:
        raise SystemExit("Pass either --url or --model")

    url = f"http://127.0.0.1:{args.port}"
    cmd = [
        sys.executable, str(ROOT / "koboldcpp.py"),
        "--model", os.path.expanduser(args.model),
        "--gpulayers", "99",
        "--contextsize", "8192",
        "--parallelrequests", "4",
        "--paralleltotalcontext", "32768",
        "--cache-ram", str(args.cache_ram),
        "--host", "127.0.0.1",
        "--port", str(args.port),
        "--skiplauncher", "--quiet",
        *args.extra_arg,
    ]
    log_f = open(args.log, "w") if args.log else subprocess.DEVNULL
    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True)
    print(f"Started server pid={proc.pid} on :{args.port}", flush=True)
    try:
        t0 = time.time()
        while True:
            try:
                with urllib.request.urlopen(url + "/ping", timeout=2) as r:
                    if r.status == 200:
                        break
            except Exception:
                if proc.poll() is not None:
                    raise RuntimeError(f"Server exited early with {proc.returncode}")
                if time.time() - t0 > 600:
                    raise RuntimeError("Server startup timeout")
                time.sleep(1.0)
        run_test(url, args.count, args.workers, args.score_every, args.layer0, args.max_ch)
    finally:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=20)
        except Exception:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except Exception:
                pass
        if args.log:
            log_f.close()
        print(f"Stopped server pid={proc.pid}", flush=True)


if __name__ == "__main__":
    main()
