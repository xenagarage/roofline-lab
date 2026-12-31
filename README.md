# roofline-lab 🧮⚡

Predict how fast a language model generates text on a machine from one number, then measure it.

Decode is the phase where a model writes its answer one token at a time. It is limited by **memory bandwidth**, the number of bytes per second the processor can read from memory, because every new token reads every weight it uses. So

```
tokens per second  ≈  effective memory bandwidth  ÷  bytes read per token
```

`roofline` measures decode speed through [Ollama](https://ollama.com), a server that runs models locally. It works out the bytes read per token for each model and fits one bandwidth number to all of them. A dense model reads all of its weights for every token. A mixture-of-experts (MoE) model sends each token through a few of its expert sub-networks, so it reads a fraction of its file. The name comes from the roofline model, which predicts performance from the hardware limit that is reached first.

## Install

Python 3.11 or newer. The tool uses the standard library only.

```bash
git clone https://github.com/xenagarage/roofline-lab
cd roofline-lab
uv sync                      # creates .venv from uv.lock
uv run roofline --help
```

[uv](https://docs.astral.sh/uv/) is the Python project manager this repo is set up for. Two other ways to run the same code:

```bash
python3 roofline.py --help            # from a checkout, nothing installed
python -m roofline_lab --help         # after installing the package
```

## Usage

```bash
roofline models                                  # installed models, dense vs MoE, bytes read per token
roofline run qwen3:8b gemma4:31b qwen3.6:35b-a3b # measure these models and fit one bandwidth
roofline run --all --spec-gbps 300 --json my-machine.json
roofline run --from-json results-m5pro.json      # re-print saved results, no Ollama needed
roofline kv qwen3:8b --tokens 32768 --users 8 --fp8
roofline parallel qwen3:4b --max 8               # 1, 2, 4, 8 simultaneous requests
```

| Command | What it does | Needs Ollama |
|---|---|---|
| `models` | Lists installed models with file size, parameter count, active parameters and bytes read per token. | yes, metadata only |
| `run` | Times `--runs` requests of `--tokens` tokens per model (defaults 3 and 128), takes the median decode speed, fits the bandwidth and prints measured against predicted speed. | yes |
| `run --from-json FILE` | Prints the same table from a saved result file. | no |
| `kv` | Prints an upper bound for the KV cache size. The KV cache holds the attention keys and values of every context token so they are computed once. | yes, metadata only |
| `parallel` | Sends 1, 2, 4, ... requests at once and prints total and per-user tokens per second. | yes |

Options before the command: `--host URL` (default `http://localhost:11434`), `--timeout SECONDS` per request (default 600), `-v` to log every request, `--version`.

Results go to stdout. Progress and errors go to stderr. Exit codes: 0 success, 1 a runtime error such as an unreachable server or a malformed result file, 2 invalid arguments, 130 interrupted. Every timed request uses temperature 0 and seed 1.

## How the numbers are computed

- **Bytes read per token** = file size × active fraction. For a dense model the fraction is 1. For an MoE model the tool reads the GGUF metadata (GGUF is the model file format Ollama uses) and counts expert weights as layers × experts × 3 matrices × model width × expert width. A token reads `expert_used_count` of `expert_count` experts and all other weights.
- **Decode speed** = median over the runs of `eval_count ÷ eval_duration` as Ollama reports them.
- **Implied bandwidth** of one model = bytes read per token × decode speed.
- **Fitted bandwidth** = median implied bandwidth of the dense models that read more than 3 GB per token. If no model qualifies, all models are used.
- **Predicted speed** = fitted bandwidth ÷ bytes read per token.
- **KV cache per token** = 2 (keys and values) × layers × KV heads × head size × bytes per value (2 for fp16, 1 with `--fp8`).

The formulas live in `src/roofline_lab/core.py`.

## Results on an Apple M5 Pro (64 GB), Ollama 0.35.0, November 2026

| Model | Type | Reads per token | Measured | Predicted | Error |
|---|---|---|---|---|---|
| qwen3:1.7b | dense | 1.4 GB | 177 tok/s | 206 | −14% |
| qwen3.6:35b-a3b | MoE | 2.2 GB | 98 tok/s | 125 | −21% |
| gemma4:26b | MoE | 2.8 GB | 81 tok/s | 99 | −18% |
| gpt-oss:20b | MoE | 2.8 GB | 66 tok/s | 101 | −35% |
| qwen3:8b | dense | 5.2 GB | 52 tok/s | 54 | −3% |
| ministral-3:14b | dense | 9.1 GB | 31 tok/s | 31 | +1% |
| gemma4:31b | dense | 19.9 GB | 14 tok/s | 14 | 0% |

Fitted on the three larger dense models: **about 280 GB/s effective bandwidth**. Dense models land within 3%. Small models and MoE models run slower than the pure bandwidth line, because fixed per-token overheads, expert routing and many small matrix multiplies don't stream memory as efficiently.

The headline: **qwen3.6:35b-a3b is a 22.6 GB file and decodes almost twice as fast as the 5.2 GB qwen3:8b**, because it only reads 2.2 GB per token.

Batching (`results-m5pro-parallel.txt`): default Ollama queues requests, so 1, 2, 4 and 8 simultaneous users all get about 91 tok/s in total. With `OLLAMA_NUM_PARALLEL=4`, total throughput rose from 57 to 112 tok/s at 4 users.

### Where these numbers came from

- `results-m5pro.json` was written by `run --json` on the M5 Pro in November 2026, before the code was split into a package. The table is the output of `roofline run --from-json results-m5pro.json`, rounded.
- `results-m5pro-parallel.txt` is the terminal output of two `parallel` runs on the same machine, with the server settings written in the file.
- Neither file has been re-measured or edited since. The restructured code prints the same report from the JSON file as the original script, byte for byte; `tests/test_report.py` checks this.
- The `bandwidth_gbps` field stored in `results-m5pro.json` is 240.6, which is the median implied bandwidth over all seven rows. The fit described on this page uses the three dense models above 3 GB and gives 280.1. `run --from-json` recomputes the fit from the rows and does not read the stored field.

## Development

```bash
make check     # ruff format --check, ruff check, ty check, pytest with a 98% coverage floor
make format    # apply ruff formatting and safe lint fixes
```

`make check` runs `uv sync --locked` first, so a fresh clone needs only uv. CI runs the same four steps on Python 3.11 to 3.15. `uvx pre-commit install` enables the hooks in `.pre-commit-config.yaml`.

The tests run offline. They pin the formulas with hand-worked cases, with the seven measured rows, and with the architecture metadata of the seven measured models (`tests/data/model-info-m5pro.json`, read from the Ollama install on the M5 Pro on 31 December 2026). Code that talks to Ollama is tested with a fake client and a replaced `urlopen`.

## Not tested

- `run` and `parallel` have not been run against a live Ollama server since the restructuring. Their code paths are covered with a fake client only. `models` and `kv` were run against a live server on 31 December 2026 and printed the same output as the original script.
- The measured numbers are from one machine, one Ollama version (0.35.0) and one month. Nothing has been measured on Linux, Windows, an NVIDIA GPU or a different Ollama version.
- The tests were run locally on Python 3.11, 3.14 and 3.15. Python 3.12 and 3.13 are covered by the CI matrix only.
- The active fraction is a share of parameters applied to file bytes. For a file that stores experts at a lower precision than the other weights, such as gpt-oss:20b (MXFP4), this underestimates the bytes read per token. No correction is applied.
- The KV cache figure is an upper bound from metadata. It has not been compared with the memory a server uses.
- Servers behind HTTPS, a proxy or authentication have not been tried.

## Files

- `src/roofline_lab/`: the package (`core`, `ollama`, `measure`, `report`, `cli`)
- `roofline.py`: runs the package from a checkout without installing it
- `results-m5pro.json`, `results-m5pro-parallel.txt`: measured results
- `tests/`: offline tests and their fixtures
- [`training/`](training/README.md): teaching material, including [`training/DEMO.md`](training/DEMO.md), a five-minute demo script
- `AGENTS.md`: commands and rules for contributors and coding agents
- `CHANGELOG.md`: what changed in each version

Related: [llm-train-serve-lab](https://github.com/xenagarage/llm-train-serve-lab) covers vLLM, prefix caching and load testing on GPUs.
