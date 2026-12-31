# roofline-lab 🧮⚡

Predict how fast a language model will generate text on your machine, from one number, then prove it.

Decode (writing one token at a time) is limited by **memory bandwidth**: every new token reads every weight it uses. So

```
tokens per second  ≈  effective memory bandwidth  ÷  bytes read per token
```

`roofline.py` measures real decode speed through Ollama, works out bytes per token for each model (all weights for dense models, only the active experts for mixture-of-experts models), and fits one bandwidth number to all of them. Standard library only.

```bash
python3 roofline.py models                          # installed models, dense vs MoE, bytes read per token
python3 roofline.py run qwen3:8b gemma4:31b qwen3.6:35b-a3b
python3 roofline.py run --from-json results-m5pro.json   # re-print saved results, no Ollama needed
python3 roofline.py kv qwen3:8b --tokens 32768 --users 8 --fp8
python3 roofline.py parallel qwen3:4b --max 8       # does serving more people at once raise total throughput?
```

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

## Files

- `roofline.py`: the tool
- `results-m5pro.json`, `results-m5pro-parallel.txt`: measured results
- [`training/DEMO.md`](training/DEMO.md): a five-minute demo script

Pairs with `~/Projects/llm-train-serve-lab`, which covers vLLM, prefix caching and load testing on GPUs.
