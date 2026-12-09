#!/usr/bin/env python3
"""friend.cpp: latency benchmark for the "voice" workload (AyusamiSwarm).

A base model speaks for several personas. Every turn sends a long, mostly unchanged
chat transcript plus per-request emotion steering whose dose changes almost every
turn, and next-speaker selection scores a handful of "\\nName:" continuations on the
same transcript. This measures the four things that workload is sensitive to:

  ttft     time to first token on a ~N-token transcript after a dose change, with
           and without "steer_from": "completion" (pure prefix reuse as a floor)
  concur   K concurrent requests with distinct doses vs the same K run serially
  score    scoring C continuations on the transcript: /api/extra/score (warm) vs
           one prompt_logprobs request per continuation (the only way before it)
  checks   correctness: steer_from with dose 0 == unsteered (greedy, token for
           token); scored logprobs == prompt_logprobs; a request after a score
           call still reuses the cache and gives the same output

Stdlib only. Start the server yourself (see FRIEND.md); --phases picks what to run,
and phases that need endpoints an older build lacks can be skipped, so the same
script measures the "before" build too.

    python tools/friend-bench/voice_bench.py --url http://127.0.0.1:5517 \\
        --phases ttft,concur,score,checks --tokens 3000 --out bench.json
"""

import argparse
import json
import random
import statistics
import threading
import time
import urllib.error
import urllib.request

WORDS = ("the a she he they we it you I my your our this that some every no light rain "
         "garden window coffee train letter song river night morning city friend book "
         "quiet loud bright soft old new strange warm cold small huge careful sudden "
         "walked laughed said thought remembered wanted found lost carried opened "
         "closed waited answered asked watched listened forgot kept made broke fixed "
         "because although while after before when if until since so but and or then "
         "really maybe always never often almost again still already just only even").split()
SPEAKERS = ["Kiko", "Amelia", "June"]


def post(url, path, body, timeout=600):
    req = urllib.request.Request(url + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read().decode())
    return data, time.perf_counter() - t0


def token_count(url, text):
    data, _ = post(url, "/api/extra/tokencount", {"prompt": text})
    return int(data.get("value", 0))


def make_transcript(url, target_tokens, seed):
    """A synthetic three-speaker chat of roughly target_tokens tokens, ending with "\\n"."""
    rng = random.Random(seed)
    lines = []
    text = ""
    while True:
        who = SPEAKERS[len(lines) % 3]
        n = rng.randint(8, 30)
        words = " ".join(rng.choice(WORDS) for _ in range(n))
        lines.append(f"{who}: {words[0].upper()}{words[1:]}.")
        if len(lines) % 20 == 0:
            text = "\n".join(lines) + "\n"
            if token_count(url, text) >= target_tokens:
                return text


def neurons(dose, layer0=12, n=16):
    """A fixed set of residual channels; only the dose changes between turns."""
    if dose == 0:
        return {}
    return {f"{layer0 + (i % 4)}:{(i * 251) % 4000}": dose for i in range(n)}


def completion(url, prompt, max_tokens, dose=None, steer_from=None, extra=None):
    body = {"prompt": prompt, "max_tokens": max_tokens, "temperature": 0.0, "top_k": 1,
            "seed": 1, "rep_pen": 1.0}
    if dose is not None:
        body["neurons"] = neurons(dose)
    if steer_from is not None:
        body["steer_from"] = steer_from
    if extra:
        body.update(extra)
    data, secs = post(url, "/v1/completions", body)
    return data, secs


def text_of(data):
    return data["choices"][0]["text"]


def phase_ttft(url, args, out):
    """Turn N and N+1 share the transcript; the dose changes. Wall time of a 1-token
    request is the time to first token (queue + prefill + one sample)."""
    base = make_transcript(url, args.tokens, 11)
    res = {}
    modes = [("same_dose_floor", False, False), ("dose_change", True, False)]
    if not args.no_steer_from:
        modes.append(("dose_change_steer_from", True, True))
    for name, change, sf in modes:
        times = []
        prompt = f"[{name}]\n" + base  # a distinct prefix per mode: no cross-mode reuse
        dose = 2.0
        completion(url, prompt + "Kiko:", 1, dose=dose, steer_from="completion" if sf else None)  # warm
        for turn in range(args.turns):
            prompt += f"{SPEAKERS[turn % 3]}: turn {turn} says something short.\n"
            if change:
                dose += 0.5
            _, secs = completion(url, prompt + "Kiko:", 1, dose=dose,
                                 steer_from="completion" if sf else None)
            times.append(secs)
        res[name] = {"median_s": statistics.median(times), "all_s": times}
        print(f"  ttft {name:26s} median {statistics.median(times)*1000:8.1f} ms  {[round(t*1000) for t in times]}")
    out["ttft"] = res


def phase_concur(url, args, out):
    """K distinct doses, short distinct prompts, fixed generation length."""
    k = args.concurrency
    res = {}
    for run, mode in enumerate(["serial", "concurrent", "serial2", "concurrent2"]):
        prompts = [make_short(i, run) for i in range(k)]
        doses = [1.0 + 0.5 * i for i in range(k)]
        t0 = time.perf_counter()
        if mode.startswith("serial"):
            for p, d in zip(prompts, doses):
                completion(url, p, args.gen, dose=d, extra={"ban_eos_token": True})
        else:
            th = [threading.Thread(target=completion, args=(url, p, args.gen),
                                   kwargs={"dose": d, "extra": {"ban_eos_token": True}}) for p, d in zip(prompts, doses)]
            for t in th: t.start()
            for t in th: t.join()
        secs = time.perf_counter() - t0
        res[mode] = secs
        print(f"  concur {mode:12s} {secs:7.2f} s  ({k} x {args.gen} tokens, distinct doses)")
    out["concur"] = res


def make_short(i, run):
    rng = random.Random(1000 * run + i)
    words = " ".join(rng.choice(WORDS) for _ in range(180))
    return f"Story {run}-{i}: {words}\n"


def phase_score(url, args, out):
    base = make_transcript(url, args.tokens, 23)
    conts = [f"{s}:" for s in SPEAKERS] + ["Narrator:", "Ava:"][: max(0, args.candidates - 3)]
    res = {}
    # before: one prompt_logprobs request per candidate (each re-prefills from scratch)
    t0 = time.perf_counter()
    lp_before = {}
    for c in conts:
        data, _ = completion(url, base + c, 1, extra={"prompt_logprobs": 0})
        items = data["choices"][0].get("prompt_logprobs") or []
        lp_before[c] = items
    res["prompt_logprobs_s"] = time.perf_counter() - t0
    print(f"  score via prompt_logprobs x{len(conts)}: {res['prompt_logprobs_s']*1000:8.1f} ms")
    if args.no_score:
        out["score"] = res
        return
    body = {"prompt": base, "continuations": conts}
    _, cold = post(url, "/api/extra/score", body)
    warm = []
    for _ in range(args.turns):
        data, secs = post(url, "/api/extra/score", body)
        warm.append(secs)
    res["score_cold_s"] = cold
    res["score_warm_median_s"] = statistics.median(warm)
    res["score_warm_all_s"] = warm
    print(f"  score endpoint cold {cold*1000:8.1f} ms, warm median {statistics.median(warm)*1000:8.1f} ms")
    out["score"] = res


def phase_checks(url, args, out):
    res = {}
    base = make_transcript(url, min(args.tokens, 1200), 37)
    prompt = base + "Amelia:"
    plain, _ = completion(url, prompt, args.gen)
    sf0, _ = completion(url, prompt, args.gen, dose=0, steer_from="completion")
    res["steer_from_dose0_equals_plain"] = text_of(plain) == text_of(sf0)
    # a real dose under steer_from must change something, and match itself on a rerun
    sfa, _ = completion(url, prompt, args.gen, dose=6.0, steer_from="completion")
    sfb, _ = completion(url, prompt, args.gen, dose=6.0, steer_from="completion")
    res["steer_from_dose_changes_output"] = text_of(sfa) != text_of(plain)
    res["steer_from_deterministic"] = text_of(sfa) == text_of(sfb)
    # no steered KV leaks into a later unsteered request on the same transcript
    plain2, _ = completion(url, prompt, args.gen)
    res["plain_after_steered_equals_plain"] = text_of(plain2) == text_of(plain)

    conts = ["Kiko:", "June: Oh", "Amelia: I think so"]
    data, _ = post(url, "/api/extra/score", {"prompt": base, "continuations": conts})
    worst = 0.0
    for c, r in zip(conts, data["results"]):
        ref, _ = completion(url, base + c, 1, extra={"prompt_logprobs": 0})
        items = [x for x in (ref["choices"][0].get("prompt_logprobs") or []) if x]
        tail = items[-len(r["tokens"]):]
        ref_ids = [x["token_id"] for x in tail]
        if ref_ids != r["tokens"]:
            res.setdefault("score_token_mismatch", []).append(c)
            continue
        for a, b in zip(r["logprobs"], (x["logprob"] for x in tail)):
            worst = max(worst, abs(a - b))
    res["score_vs_prompt_logprobs_max_abs_diff"] = worst
    res["score_matches_prompt_logprobs"] = worst < 2e-2 and "score_token_mismatch" not in res
    after, _ = completion(url, prompt, args.gen)
    res["output_after_score_unchanged"] = text_of(after) == text_of(plain)
    for k, v in res.items():
        print(f"  check {k}: {v}")
    out["checks"] = res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:5517")
    ap.add_argument("--phases", default="ttft,concur,score,checks")
    ap.add_argument("--tokens", type=int, default=3000, help="transcript length")
    ap.add_argument("--turns", type=int, default=4)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--gen", type=int, default=48)
    ap.add_argument("--candidates", type=int, default=5)
    ap.add_argument("--no-steer-from", action="store_true", help="server predates steer_from")
    ap.add_argument("--no-score", action="store_true", help="server predates /api/extra/score")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    out = {"args": vars(args)}
    for ph in args.phases.split(","):
        print(f"[{ph}]")
        {"ttft": phase_ttft, "concur": phase_concur, "score": phase_score, "checks": phase_checks}[ph](args.url, args, out)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
