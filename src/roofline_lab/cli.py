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
import logging
import sys
from urllib.parse import urlsplit

from roofline_lab import __version__, core, measure, report
from roofline_lab.errors import RooflineError
from roofline_lab.ollama import DEFAULT_HOST, DEFAULT_TIMEOUT, OllamaClient

log = logging.getLogger("roofline_lab")

EXIT_OK = 0
EXIT_ERROR = 1  # a RooflineError: bad file, unreachable server, missing model
EXIT_USAGE = 2  # argparse rejected the arguments
EXIT_INTERRUPTED = 130


def positive_int(text: str) -> int:
    """argparse type: a whole number of at least 1."""
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a whole number") from None
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {value}")
    return value


def positive_float(text: str) -> float:
    """argparse type: a finite number above 0."""
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number") from None
    if not 0 < value < float("inf"):
        raise argparse.ArgumentTypeError(f"must be a finite number above 0, got {text}")
    return value


def http_url(text: str) -> str:
    """argparse type: an http or https URL with a host, without a trailing slash."""
    parts = urlsplit(text)
    if parts.scheme not in ("http", "https") or not parts.netloc:
        raise argparse.ArgumentTypeError(
            f"{text!r} is not an http(s) URL; expected something like {DEFAULT_HOST}"
        )
    return text.rstrip("/")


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
    if args.json:
        report.prepare_output(args.json)
    sizes = client.installed()
    models = sorted(sizes, key=lambda m: sizes[m]) if args.all else args.models
    if not models:
        raise RooflineError(f"no models are installed on {client.host}")
    missing = [m for m in models if m not in sizes]
    if missing:
        raise RooflineError(
            f"not installed: {', '.join(missing)}  (try: ollama pull {missing[0]})"
        )

    rows = []
    for m in models:
        log.info("measuring %s ...", m)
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
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    p.add_argument(
        "--host", type=http_url, default=DEFAULT_HOST, help=f"Ollama URL (default {DEFAULT_HOST})"
    )
    p.add_argument(
        "--timeout",
        type=positive_float,
        default=DEFAULT_TIMEOUT,
        metavar="SECONDS",
        help=f"give up on one request after this long (default {DEFAULT_TIMEOUT:g})",
    )
    p.add_argument(
        "-v", "--verbose", action="store_true", help="log every request and its duration to stderr"
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("models", help="list installed models with their active size")

    r = sub.add_parser("run", help="measure decode speed and fit one bandwidth to all models")
    r.add_argument("models", nargs="*", help="model names as `ollama list` shows them")
    r.add_argument("--all", action="store_true", help="measure every installed model")
    r.add_argument(
        "--runs", type=positive_int, default=3, help="timed requests per model (default 3)"
    )
    r.add_argument(
        "--tokens", type=positive_int, default=128, help="tokens per request (default 128)"
    )
    r.add_argument(
        "--spec-gbps",
        type=positive_float,
        help="your chip's advertised memory bandwidth, for comparison",
    )
    r.add_argument("--json", metavar="FILE", help="also write results to this file")
    r.add_argument(
        "--from-json", metavar="FILE", help="re-print a saved result file without measuring"
    )

    k = sub.add_parser("kv", help="KV cache size for a context length")
    k.add_argument("model")
    k.add_argument(
        "--tokens", type=positive_int, default=8192, help="context length (default 8192)"
    )
    k.add_argument("--users", type=positive_int, default=1, help="simultaneous users (default 1)")
    k.add_argument("--fp8", action="store_true", help="1 byte per cached value in place of 2")

    q = sub.add_parser("parallel", help="1, 2, 4 ... simultaneous requests")
    q.add_argument("model")
    q.add_argument(
        "--max", type=positive_int, default=8, help="largest number of users (default 8)"
    )
    q.add_argument(
        "--tokens", type=positive_int, default=128, help="tokens per request (default 128)"
    )
    return p


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse and cross-check arguments. Exits with code 2 on a usage error."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.cmd == "run":
        if args.from_json and (args.models or args.all):
            parser.error("--from-json re-prints a saved file; do not also name models or --all")
        if args.models and args.all:
            parser.error("give model names or --all, not both")
        if not (args.from_json or args.models or args.all):
            parser.error("nothing to measure: give model names, --all, or --from-json FILE")
    return args


def configure_logging(verbose: bool) -> None:
    """Send the package's log messages to stderr, so stdout carries results only."""
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("%(message)s"))
    log.handlers[:] = [handler]
    log.setLevel(logging.DEBUG if verbose else logging.INFO)


def main(argv: list[str] | None = None) -> int:
    """Run the command line. Returns the process exit code."""
    args = parse_args(argv)
    configure_logging(args.verbose)
    try:
        COMMANDS[args.cmd](args, OllamaClient(args.host, args.timeout))
    except RooflineError as e:
        log.error("roofline: error: %s", e)
        return EXIT_ERROR
    except KeyboardInterrupt:
        log.error("roofline: interrupted")
        return EXIT_INTERRUPTED
    return EXIT_OK
