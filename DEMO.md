# Five-minute demo 🎤

Ollama running, models pulled. Terminal font large.

## 0. Frame (30 s) 🧭

> "Inference engineering is the part of AI that decides how fast and how cheaply a model answers. The first law is simple: when a model writes, every new token has to read its weights from memory. So speed is bandwidth divided by bytes. I'll predict my laptop's speed for seven models from one number, then measure it."

## 1. The inventory (45 s) 📦

`python3 roofline.py models`

Point at the last column. "A 22.6 GB model that reads 2.2 GB per token. That's mixture-of-experts: each token only uses a few experts."

## 2. The prediction (2 min) 📈

`python3 roofline.py run --from-json results-m5pro.json` (or a live `run` with two or three models if there's time: each takes ~20 s)

- "Three dense models, from 5 to 20 GB, all imply about 280 GB/s. The prediction is within 3%."
- "The 35B MoE model decodes at 98 tokens a second, nearly twice the 8B dense model."
- "MoE and tiny models fall below the line. That gap is where engineering work lives: routing overhead, small kernels, fixed costs per token."

## 3. Batching (1 min) 👥

Show `results-m5pro-parallel.txt`.

- "Default Ollama serves one request at a time: total throughput stays at 91 no matter how many users."
- "Turn on parallel slots and four users get 112 tokens a second in total. On a GPU server with continuous batching, like vLLM, the effect is much larger. That one fact is why serving costs what it costs."

## 4. Memory for context (30 s) 🧠

`python3 roofline.py kv qwen3:8b --tokens 32768 --users 8 --fp8`

"Every token of context costs memory. Eight users with 32K context on an 8B model need about 19 GB of cache even in FP8. Memory, not compute, decides how many people one machine can serve."

## 5. Close (15 s) ✅

> "Measure, model, then optimise. If you can predict the number before you see it, you understand the system."

## Questions you may get ❓

- **"Why is the 1.7B model below the line?"** Fixed costs per token (kernel launches, sampling, Python and HTTP overhead) matter more when the weights are tiny.
- **"Why is gpt-oss further off than the other MoE models?"** Its experts are MXFP4 and the rest is higher precision, so the parameter fraction underestimates the bytes it reads. My estimate treats every byte as equal.
- **"Is prefill bandwidth-bound too?"** No. Prefill processes the whole prompt in parallel, so it's limited by compute, which is why time to first token scales differently.
- **"Would a GPU change the picture?"** Same law, different numbers: an H100 has about 3.35 TB/s, roughly 12 times this laptop.
