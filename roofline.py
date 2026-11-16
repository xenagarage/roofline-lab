#!/usr/bin/env python3
"""roofline.py: predict how fast a model decodes on your machine, then check.

Decode (generating one token at a time) is limited by memory bandwidth: for every
new token the hardware has to read every weight that token uses. So

    tokens per second  ~=  memory bandwidth  /  bytes read per token

This script measures real decode speed through Ollama, works out how many bytes
each model reads per token (all weights for dense models, only the active experts
for mixture-of-experts models), and shows how well one bandwidth number explains
every model you have.

    python3 roofline.py models                       # what's installed, dense vs MoE, active size
    python3 roofline.py run qwen3:1.7b qwen3:8b qwen3.6:35b-a3b
    python3 roofline.py run --all --spec-gbps 300    # compare with your chip's advertised bandwidth
    python3 roofline.py kv qwen3:8b --tokens 32768   # KV cache size for a context length
    python3 roofline.py parallel qwen3:4b --max 8    # does serving more users cost more time?

Only the standard library. Needs Ollama running on localhost:11434 (or --host).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import threading
import time
import urllib.request

HOST = "http://localhost:11434"
PROMPT = (
    "Write a detailed, plain-English explanation of how a refrigerator moves heat from inside "
    "the box to the room. Cover the compressor, condenser, expansion valve and evaporator."
)


# ---------- Ollama helpers ----------

def call(path: str, body: dict | None = None, timeout: float = 600) -> dict:
    req = urllib.request.Request(
        HOST + path,
        data=json.dumps(body).encode() if body is not None else None,
        headers={"Content-Type": "application/json"},
        method="POST" if body is not None else "GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def installed() -> dict[str, int]:
    return {m["name"]: m["size"] for m in call("/api/tags")["models"]}


def info(model: str) -> dict:
    d = call("/api/show", {"model": model})
    mi = {k.split(".", 1)[-1] if not k.startswith("general.") else k: v for k, v in d.get("model_info", {}).items()}
    return {"details": d.get("details", {}), "mi": mi}


def generate(model: str, num_predict: int, prompt: str = PROMPT) -> dict:
    return call("/api/generate", {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "think": False,
        "keep_alive": "5m",
        "options": {"num_predict": num_predict, "temperature": 0, "seed": 1},
    })


# ---------- the model of the model ----------

def active_fraction(mi: dict) -> tuple[float, float, float]:
    """Return (total_params, active_params, fraction) using GGUF metadata.

    For MoE models: expert weights = layers x experts x 3 matrices x d_model x d_expert.
    Only expert_used_count of expert_count experts are read per token; everything else
    (attention, shared experts, embeddings, router) is read every time."""
    total = float(mi.get("general.parameter_count") or 0)
    n_exp = mi.get("expert_count")
    if not total or not n_exp:
        return total, total, 1.0
    used = mi.get("expert_used_count", 1)
    layers = mi.get("block_count", 0)
    d_model = mi.get("embedding_length", 0)
    d_exp = mi.get("expert_feed_forward_length") or mi.get("feed_forward_length", 0)
    expert_params = layers * n_exp * 3 * d_model * d_exp
    if not (0 < expert_params < total):
        return total, total, 1.0
    active = total - expert_params * (1 - used / n_exp)
    return total, active, active / total


def kv_bytes_per_token(mi: dict, kv_bytes: float = 2.0) -> float:
    layers = mi.get("block_count", 0)
    kv_heads = mi.get("attention.head_count_kv") or mi.get("attention.head_count", 0)
    if isinstance(kv_heads, list):  # per-layer lists in some architectures
        kv_heads = max(kv_heads) if kv_heads else 0
    head_dim = mi.get("attention.key_length") or (mi.get("embedding_length", 0) / max(mi.get("attention.head_count", 1) or 1, 1))
    return 2 * layers * kv_heads * head_dim * kv_bytes  # keys + values


def gb(x: float) -> str:
    return f"{x / 1e9:.1f} GB"


# ---------- commands ----------

def cmd_models(args: argparse.Namespace) -> None:
    sizes = installed()
    print(f"{'model':<24}{'file':>9}{'params':>9}{'active':>9}{'reads/token':>13}  type")
    for name, size in sorted(sizes.items(), key=lambda kv: kv[1]):
        i = info(name)
        total, active, frac = active_fraction(i["mi"])
        kind = "MoE" if frac < 0.99 else "dense"
        print(f"{name:<24}{gb(size):>9}{total / 1e9:>8.1f}B{active / 1e9:>8.1f}B{gb(size * frac):>13}  {kind}")


def measure(model: str, size: int, runs: int, tokens: int) -> dict:
    i = info(model)
    total, active, frac = active_fraction(i["mi"])
    generate(model, 8)  # load into memory and warm up
    decode, prefill = [], []
    for _ in range(runs):
        r = generate(model, tokens)
        if r.get("eval_count") and r.get("eval_duration"):
            decode.append(r["eval_count"] / (r["eval_duration"] / 1e9))
        if r.get("prompt_eval_count") and r.get("prompt_eval_duration"):
            prefill.append(r["prompt_eval_count"] / (r["prompt_eval_duration"] / 1e9))
    bytes_per_tok = size * frac
    tps = statistics.median(decode) if decode else 0.0
    return {
        "model": model, "kind": "MoE" if frac < 0.99 else "dense", "file": size,
        "active_frac": frac, "bytes_per_tok": bytes_per_tok, "decode_tps": tps,
        "prefill_tps": statistics.median(prefill) if prefill else 0.0,
        "implied_gbps": bytes_per_tok * tps / 1e9,
        "quant": i["details"].get("quantization_level", "?"),
    }


def report(rows: list[dict], spec_gbps: float | None) -> float:
    # Calibrate on the dense models above 3 GB: small models are dominated by fixed
    # per-token overheads, and MoE models pay extra for routing and small matmuls.
    calib = [r for r in rows if r["kind"] == "dense" and r["bytes_per_tok"] > 3e9] or rows
    bw = statistics.median(r["implied_gbps"] for r in calib) * 1e9
    print()
    print(f"{'model':<22}{'type':>6}{'reads/tok':>11}{'measured':>11}{'predicted':>11}{'error':>8}{'implied BW':>13}")
    for r in sorted(rows, key=lambda r: -r["decode_tps"]):
        pred = bw / r["bytes_per_tok"] if r["bytes_per_tok"] else 0
        err = (r["decode_tps"] - pred) / pred * 100 if pred else 0
        print(f"{r['model']:<22}{r['kind']:>6}{gb(r['bytes_per_tok']):>11}"
              f"{r['decode_tps']:>9.1f}/s{pred:>9.1f}/s{err:>+7.0f}%{r['implied_gbps']:>8.0f} GB/s")
    print()
    print(f"Fitted on {len(calib)} dense model(s): about {bw / 1e9:.0f} GB/s of effective memory bandwidth.")
    if spec_gbps:
        print(f"That's {bw / 1e9 / spec_gbps * 100:.0f}% of the {spec_gbps:.0f} GB/s you gave as the chip's spec.")
    fast = max(rows, key=lambda r: r["decode_tps"] if r["kind"] == "MoE" else 0)
    if fast["kind"] == "MoE":
        print(f"Note {fast['model']}: a {gb(fast['file'])} file that reads only {gb(fast['bytes_per_tok'])} per token.")
    return bw


def cmd_run(args: argparse.Namespace) -> None:
    if args.from_json:
        with open(args.from_json) as f:
            report(json.load(f)["rows"], args.spec_gbps)
        return
    sizes = installed()
    models = sorted(sizes, key=sizes.get) if args.all else args.models
    missing = [m for m in models if m not in sizes]
    if missing:
        sys.exit(f"not installed: {', '.join(missing)}  (try: ollama pull {missing[0]})")

    rows = []
    for m in models:
        print(f"measuring {m} ...", file=sys.stderr, flush=True)
        rows.append(measure(m, sizes[m], args.runs, args.tokens))

    bw = report(rows, args.spec_gbps)
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"bandwidth_gbps": bw / 1e9, "rows": rows}, f, indent=2)
        print(f"wrote {args.json}")


def cmd_kv(args: argparse.Namespace) -> None:
    i = info(args.model)
    per_tok = kv_bytes_per_token(i["mi"], 1.0 if args.fp8 else 2.0)
    total = per_tok * args.tokens * args.users
    print(f"{args.model}: {per_tok / 1024:.0f} KiB of KV cache per token ({'fp8' if args.fp8 else 'fp16'})")
    print(f"{args.tokens:,} tokens x {args.users} user(s) = {gb(total)}")
    print("Note: models with sliding-window or linear-attention layers need less than this upper bound.")


def cmd_parallel(args: argparse.Namespace) -> None:
    generate(args.model, 8)
    print(f"{'users':>6}{'wall time':>11}{'total tok/s':>13}{'per-user tok/s':>16}")
    n = 1
    while n <= args.max:
        results: list[dict] = []
        def one() -> None:
            results.append(generate(args.model, args.tokens))
        threads = [threading.Thread(target=one) for _ in range(n)]
        t0 = time.perf_counter()
        for t in threads: t.start()
        for t in threads: t.join()
        wall = time.perf_counter() - t0
        toks = sum(r.get("eval_count", 0) for r in results)
        print(f"{n:>6}{wall:>10.1f}s{toks / wall:>13.1f}{toks / wall / n:>16.1f}")
        n *= 2
    print("If total tok/s climbs while wall time barely moves, the server is batching:")
    print("the weights are read once per step and shared by every user in the batch.")
    print("If total tok/s stays flat, requests are queued one after another (check OLLAMA_NUM_PARALLEL).")


def main() -> None:
    global HOST
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default=HOST)
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("models", help="list installed models with their active size")

    r = sub.add_parser("run", help="measure decode speed and fit one bandwidth to all models")
    r.add_argument("models", nargs="*")
    r.add_argument("--all", action="store_true")
    r.add_argument("--runs", type=int, default=3)
    r.add_argument("--tokens", type=int, default=128)
    r.add_argument("--spec-gbps", type=float, help="your chip's advertised memory bandwidth, for comparison")
    r.add_argument("--json", help="also write results to this file")
    r.add_argument("--from-json", help="re-print a saved result file without measuring")

    k = sub.add_parser("kv", help="KV cache size for a context length")
    k.add_argument("model")
    k.add_argument("--tokens", type=int, default=8192)
    k.add_argument("--users", type=int, default=1)
    k.add_argument("--fp8", action="store_true")

    q = sub.add_parser("parallel", help="1, 2, 4 ... simultaneous requests")
    q.add_argument("model")
    q.add_argument("--max", type=int, default=8)
    q.add_argument("--tokens", type=int, default=128)

    args = p.parse_args()
    HOST = args.host.rstrip("/")
    {"models": cmd_models, "run": cmd_run, "kv": cmd_kv, "parallel": cmd_parallel}[args.cmd](args)


if __name__ == "__main__":
    main()
