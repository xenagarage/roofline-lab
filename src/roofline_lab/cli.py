"""roofline: predict how fast a model decodes on your machine, then check.

Decode (generating one token at a time) is limited by memory bandwidth: for every
new token the hardware has to read every weight that token uses. So

    tokens per second  ~=  memory bandwidth  /  bytes read per token

This tool measures real decode speed through Ollama, works out how many bytes
each model reads per token (all weights for dense models, only the active experts
for mixture-of-experts models), and shows how well one bandwidth number explains
every model you have.

    roofline models                       # what's installed, dense vs MoE, active size
    roofline run qwen3:1.7b qwen3:8b qwen3.6:35b-a3b
    roofline run --all --spec-gbps 300    # compare with your chip's advertised bandwidth
    roofline kv qwen3:8b --tokens 32768   # KV cache size for a context length
    roofline parallel qwen3:4b --max 8    # does serving more users cost more time?

Only the standard library. Needs Ollama running on localhost:11434 (or --host).
"""

from __future__ import annotations

import argparse
import sys

from roofline_lab import core, measure, report
from roofline_lab.ollama import DEFAULT_HOST, OllamaClient


def cmd_models(args: argparse.Namespace, client: OllamaClient) -> None:
    sizes = client.installed()
    print(report.MODELS_HEADER)
    for name, size in sorted(sizes.items(), key=lambda kv: kv[1]):
        _, mi = measure.model_info(client, name)
        total, active, frac = core.active_fraction(mi)
        print(report.models_row(name, size, total, active, frac))


def print_report(rows: list[dict], spec_gbps: float | None) -> float:
    lines, bw = report.report_lines(rows, spec_gbps)
    print("\n".join(lines))
    return bw


def cmd_run(args: argparse.Namespace, client: OllamaClient) -> None:
    if args.from_json:
        print_report(report.load_rows(args.from_json), args.spec_gbps)
        return
    sizes = client.installed()
    models = sorted(sizes, key=lambda m: sizes[m]) if args.all else args.models
    missing = [m for m in models if m not in sizes]
    if missing:
        sys.exit(f"not installed: {', '.join(missing)}  (try: ollama pull {missing[0]})")

    rows = []
    for m in models:
        print(f"measuring {m} ...", file=sys.stderr, flush=True)
        rows.append(measure.measure(client, m, sizes[m], args.runs, args.tokens))

    bw = print_report(rows, args.spec_gbps)
    if args.json:
        report.save_rows(args.json, bw, rows)
        print(f"wrote {args.json}")


def cmd_kv(args: argparse.Namespace, client: OllamaClient) -> None:
    _, mi = measure.model_info(client, args.model)
    per_tok = core.kv_bytes_per_token(mi, 1.0 if args.fp8 else 2.0)
    print("\n".join(report.kv_lines(args.model, per_tok, args.tokens, args.users, args.fp8)))


def cmd_parallel(args: argparse.Namespace, client: OllamaClient) -> None:
    measure.warm_up(client, args.model)
    print(report.PARALLEL_HEADER)
    for row in measure.parallel_sweep(client, args.model, args.max, args.tokens):
        print(report.parallel_row(row))
    print("\n".join(report.PARALLEL_FOOTER))


COMMANDS = {"models": cmd_models, "run": cmd_run, "kv": cmd_kv, "parallel": cmd_parallel}


def build_parser() -> argparse.ArgumentParser:
    """The argument parser for the `roofline` command."""
    p = argparse.ArgumentParser(
        prog="roofline",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--host", default=DEFAULT_HOST)
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("models", help="list installed models with their active size")

    r = sub.add_parser("run", help="measure decode speed and fit one bandwidth to all models")
    r.add_argument("models", nargs="*")
    r.add_argument("--all", action="store_true")
    r.add_argument("--runs", type=int, default=3)
    r.add_argument("--tokens", type=int, default=128)
    r.add_argument(
        "--spec-gbps", type=float, help="your chip's advertised memory bandwidth, for comparison"
    )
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
    return p


def main(argv: list[str] | None = None) -> int:
    """Run the command line. Returns the process exit code."""
    args = build_parser().parse_args(argv)
    COMMANDS[args.cmd](args, OllamaClient(args.host))
    return 0
