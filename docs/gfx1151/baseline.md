# gfx1151 (Strix Halo) performance baseline — spike S3

Status: **WIP** — numbers land here as the spike proceeds.

## 1. Tooling (`scripts/bench/`)

Stdlib-only Python with unit tests (`python3 -m unittest discover tests`):

- `gguf_info.py` — minimal GGUF v3 reader (KV metadata + tensor info,
  ggml quant block-layout table).
- `roofline.py` — active-parameter bytes per decoded token for MoE GGUFs
  and the decode ceiling `tok/s = bandwidth / bytes_per_token`.
- `parse_llama_bench.py` — header-driven parser for
  `llama-bench --output-format csv`, per-test repetition summaries.

## 2. llama.cpp baseline (TODO)

## 3. GPU memory bandwidth (TODO)

## 4. Roofline and comparison (TODO)
