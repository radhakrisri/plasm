# gfx1151 (Strix Halo) performance baseline — spike S3

Status: **complete** for the pp/tg baseline, the strix-2 bandwidth point and
the roofline; real expert-overlap measurement is a called-out follow-up (§4.3).

Backlog: https://github.com/radhakrisri/plasm/issues/6 (S3).
Host: `strix-2` (AMD RYZEN AI MAX+ 395 w/ Radeon 8060S, gfx1151), shared with
the CI GPU runner; every GPU command ran under `flock /srv/plasm/gpu.lock`.

## 1. Tooling (`scripts/bench/`)

Stdlib-only Python with unit tests (`python3 -m unittest discover tests`):

- `gguf_info.py` — minimal GGUF v3 reader (KV metadata + tensor info,
  ggml quant block-layout table incl. the IQ4_XS/IQ4_NL blocks used by
  UD-Q4_K_M; `merge_ggufs()` joins split-GGUF shards).
- `roofline.py` — active-parameter bytes per decoded token for MoE GGUFs
  (expert-union batch model from S5; since D1 #29 this is the single roofline
  script — `scripts/gfx1151/roofline.py` was merged into it and deleted)
  and the decode ceiling `tok/s = bandwidth / bytes_per_token`.
- `parse_llama_bench.py` — header-driven parser for
  `llama-bench --output-format csv`, per-test repetition summaries.
- `llama.cpp/Containerfile` + `llama.cpp/run.sh` — pinned rootless-Podman
  build and locked runner (owner decision: nothing installed on the host).

## 2. llama.cpp baseline

### 2.1 Build provenance (pinned, containerised)

Per the owner decision of 2026-12, llama.cpp is built **in a rootless Podman
container**; nothing is installed or unpacked on the host outside `~/work`.
`scripts/bench/llama.cpp/Containerfile`:

| item | value |
|---|---|
| base image | `docker.io/rocm/dev-ubuntu-24.04:10.1.0-full` |
| base digest | `sha256:5ed1362ea542a928651e4c710b44024ebe98870f74159cb70f0265aec8ef0abe` (config id `6723e8625481…`) |
| container ROCm | 10.1 (dev image) |
| host kernel driver | kernel `7.0.0-48-generic`, amdgpu/KFD (ROCm 10.1 runtime on host) |
| llama.cpp tag | `b13190` (commit `e43fe3ba5c48839c749b328a44ea35cd85ce93df`) |
| build flags | `-DCMAKE_BUILD_TYPE=Release -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1151 -DLLAMA_CURL=OFF` |
| built image | `s3-llama-bench:latest`, image id `5d035d33e435…` |
| binary | `llama-bench 1.1.1-dev (build 1, commit e43fe3b)`, GNU 13.3.0 |

llama.cpp sources are **not** modified. Build on strix-2 as the unprivileged
user: `podman build -t s3-llama-bench:latest -f scripts/bench/llama.cpp/Containerfile .`

Host toolchain note (owner follow-up): a *source* build directly on strix-2 is
not possible without sudo — the host has the ROCm 10.1 **runtime** but not the
HIP/hipBLAS CMake **dev** packages (`hip-config.cmake` absent), so
`GGML_HIP=ON` configure fails on `hip/hip_runtime.h`. The container route is
the sanctioned path; Vulkan is unavailable on the host (no ICDs).

### 2.2 Model

`/srv/plasm/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_M-0000{1,2}-of-00002.gguf`
(split GGUF; 35,173,580,288 B total, 56,376,690,560 params reported by
llama.cpp — the count includes the 20.5 B-value per-layer token-embedding
(PLE) table, see §4). Checksums in the model dir `SHA256SUMS`.

### 2.3 Commands

```sh
# pp512 at llama-bench default batching (-b 2048, -ub 512), 3 reps
scripts/bench/llama.cpp/run.sh \
    -m /models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
    -p 512 -n 0 -r 3 -o csv
# ubatch sweep (optional)
scripts/bench/llama.cpp/run.sh … -p 512 -n 0 -r 3 -ub 256 -o csv
scripts/bench/llama.cpp/run.sh … -p 512 -n 0 -r 3 -ub 1024 -o csv

# tg128 at batch 1 (the decode baseline), 3 reps
scripts/bench/llama.cpp/run.sh \
    -m /models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
    -p 512 -n 128 -b 1 -ub 1 -r 3 -o csv

# tg128 at ~16k context depth
scripts/bench/llama.cpp/run.sh \
    -m /models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
    -p 512 -n 128 -d 16384 -b 1 -ub 1 -r 3 -o csv
```

`-d 16384` fills the context to 16k before each rep's 128-token generation
(`cparams.n_ctx = n_prompt + n_gen + n_depth`; the depth fill is cached across
repetitions by llama-bench).

### 2.4 Results (strix-2, container build, 3 reps each)

| test | -b / -ub | depth | tok/s (mean of 3) | stddev |
|---|---|---:|---:|---:|
| pp512 | 2048 / 512 (default) | 0 | **1322.50** | 15.53 |
| pp512 | 2048 / 256 | 0 | 1200.29 | 11.49 |
| pp512 | 2048 / 1024 | 0 | 1311.61 | 16.44 |
| tg128 | 1 / 1 | 0 | **44.514** | 0.007 |
| tg128 | 1 / 1 | 16384 | **39.911** | 0.003 |

Prompt processing is ~30× decode: at the default ubatch the 512-token prompt is
one batched GEMM pass per layer, while tg128 at b=1 streams every active weight
per token. A `-ub 1` pp512 run measures 45.69 tok/s — i.e. the single-token
path, **not** prompt processing; the earlier draft of this doc quoted that
number as "pp512". Decode at 16k depth costs 10.3 % (44.51 → 39.91 tok/s): the
KV/SSM-state read grows with context while the weight stream does not.

Cross-check with the pinned prebuilt release binary, run **inside the same
base container** (owner preference: no host-side binaries) —
`llama-b1405-ubuntu-rocm-gfx1151-x64.zip`, sha256
`c8d547dbd19c6effc0c60094d191325c9ca93eb4bac5d42d4a05262106b895cd`, same
llama.cpp commit `e43fe3ba5`, Clang 24.0.0, mounted at `/prebuilt`:

| test | -b / -ub | container build | prebuilt (in container) | delta |
|---|---|---:|---:|---:|
| pp512 | 2048 / 512 | 1322.50 | 1326.12 ± 8.39 | +0.3 % |
| tg128 | 1 / 1 | 44.514 | 45.521 ± 0.010 | +2.3 % |

The two toolchains agree within 2.3 %; the container build is the canonical
baseline. (The prebuilt was additionally run on the host once, before the
core decision to containerise: pp512 45.69 / tg128 45.64 tok/s at `-ub 1`,
consistent with the in-container numbers.)

Device line (both builds): `AMD Radeon 8060S Graphics, gfx1151 (0x1151),
VMM: no, Wave Size: 32, VRAM: 114688 MiB`, backend ROCm.

## 3. GPU memory bandwidth

Primary source: **S5**, `scripts/gfx1151/bw_probe.hip` (merged in PR #24),
measured on strix-1 under the GPU lock: `read_gbps=224.29
read_gbps_best=224.89 write_gbps=198.60 copy_gbps=193.26`
(= 87.6 % of the LPDDR5X-8000 256-bit theoretical 256 GB/s; see
`docs/gfx1151/design.md` §3.2). S3 does **not** duplicate that work.

Second data point (strix-2, same probe compiled with hipcc inside the pinned
base container, under `flock /srv/plasm/gpu.lock`):

```
BW_PROBE read_gbps=228.91 read_gbps_best=229.07
BW_PROBE write_gbps=200.32
BW_PROBE copy_gbps=194.06
```

228.91 GB/s is +2.1 % over strix-1's 224.29 — the two machines agree within
probe noise. The roofline below uses strix-1's **224.29** as the conservative
planning number; using 228.91 would raise the B=1 ceiling from 69.16 to
70.58 tok/s without changing any conclusion.

## 4. Roofline and comparison

### 4.1 Bytes per decoded token (measured from the GGUF, not assumed)

`scripts/bench/roofline.py` reads both GGUF shards (merged tensor table;
total 35,173,580,288 B matches llama.cpp's `model_size` exactly) and classifies
every tensor by the bytes a B=1 decode step actually streams:

```
$ python3 scripts/bench/roofline.py \
    --gguf shard1.gguf --gguf shard2.gguf --bandwidth-gbs 224.29
attn_bytes             1,296,037,888   # Q8_0/F32 in UD-Q4_K_M, not 4.85 bpw
experts_total_bytes   20,703,084,544   # 256 experts x 41 layers
experts_active_bytes     646,971,392   # 8 routed experts per token
shared_bytes             136,192,000   # shared experts, read every token
output_bytes             540,344,320   # Q8_0 LM head, full GEMV per token
other_bytes              623,539,712   # routers, indexers, hyperconnections
embedding_bytes                1,408   # one lookup row
active_bytes_per_token   3,243,086,720
decode_ceiling_tps            69.16    # at 224.29 GB/s
```

The 11.52 GB `per_layer_token_embd.weight` (PLE lookup table) is indexed per
token and never streamed as a GEMV; it is excluded (it is also why llama.cpp
reports 56.4 B "params" for a 35 B model).

### 4.2 Measured vs roofline

| model of bytes/token | GB/token | ceiling @224.29 GB/s | measured 44.51 tok/s = |
|---|---:|---:|---:|
| GGUF-measured (§4.1) | 3.243 | 69.16 tok/s | **64.4 %** |
| S5 idealised 4.85 bpw (`design.md` §4) | 1.795 | 125.0 tok/s | 35.6 % |

The gap between the two rows is the UD-Q4_K_M quant mix: S5's constant-bpw
model assumes every active weight at ~4.85 bpw, but the GGUF stores most of
the non-expert stream above that:

| tensor family (example) | stored as | eff. bpw | GB/token (B=1) |
|---|---|---:|---:|
| routed experts `blk.*.ffn_{gate,up,down}_exps` (8 of 256) | Q4_K/Q5_K/Q6_K/IQ4_XS mix | 5.02 | 0.647 |
| GDN projections `blk.*.attn_qkv_gate`, `blk.*.ssm_out` | Q8_0 | 8.50 | 1.070 |
| GQA projections `blk.*.attn_{q,k,v,o}` + ple/nextn misc | Q8_0/F32/BF16 | ~9 | 0.356 |
| hyperconnections `blk.*.hc_{attn,ffn}_{up,down_inject}` | Q8_0 | 8.44 | 0.371 |
| shared experts `blk.*.ffn_*_shexp` | Q8_0/Q5_K | 8.44 | 0.136 |
| LM head `output.weight` | Q8_0 | 8.50 | 0.540 |
| routers + indexers `blk.*.ffn_gate_inp*`, `blk.*.indexer.*` | F32/BF16 | ~25.6 | 0.115 |
| SSM state + norms `ssm_{a,dt.bias,conv1d,norm}` | F32 | ~32 | 0.008 |
| **total active stream** | | | **3.243** |

Effective bpw per family, measured from the tensor table: experts 5.02 (the
Q4_K/Q5_K/Q6_K/IQ4_XS mix is *above* 4.85), everything non-expert 8.4–32.
Splitting the 3.243 GB: non-expert active stream **2.596 GB** vs S5's idealised
1.186 GB (2.370 B params × 4.85/8) — the +1.41 GB/token is exactly the
Q8_0/F32 attention-and-head storage. Effect on the ceiling: **125.0 → 69.16
tok/s (−44.7 %)**; measured llama.cpp decode (44.51 tok/s) is 64.4 % of the
GGUF-measured ceiling but only 35.6 % of S5's idealised one. `design.md` §4
(D1-corrected) now quotes the GGUF-measured row as the ceiling for this binary.

At B=1 ~36 % of the weight-stream budget is lost to kernel launch / gather /
router / non-weight overhead — the headroom the gfx1201-style kernels chase.

### 4.3 MoE batch / expert-overlap model

`scripts/bench/roofline.py` mirrors S5's expert-union model:
`E(B) = N·(1 − (1 − K/N)^B)` distinct routed experts over B verified tokens
(E(8) ≈ 57.4 of 256), with `step_active_bytes(info, batch, overlap)`
interpolating between the full-overlap bound (identical routing) and the
independent-routing bound. At B=1 the two coincide, so the B=1 numbers above
are overlap-independent.

**Real expert overlap across consecutive tokens is not measurable with
llama.cpp as-is**: it would require router-selection introspection, and
patching llama.cpp is out of scope for S3 (owner constraint). No draft model
is present on strix-2 for speculative decode either. Follow-up: measure the
overlap with a router-dump build or via the plasm kernels' own dedup counters
(`k_moe_dedup_b4`), then feed it into `step_active_bytes(..., overlap=…)`;
the bounds in `design.md` §4 (D1-corrected: 27–62 % efficiency band) already
frame the answer.

### 4.4 Upstream R9700 comparison

`docs/gfx1151/design.md` §4 already tabulates the upstream README engines
against the roofline at 640 GB/s (D1 #29 recomputes it from the GGUF-measured
bytes: B=8 lands at ~27–28 % of the full-overlap bound and ~59–62 % of the
independent-routing bound). Those runs use EXL3/other quant formats that
`gguf_info.py` does not parse, so no GGUF-based recomputation is offered
here; the tooling gap (an EXL3 tensor reader) is a follow-up, not a blocker
for this baseline.

## 5. Reproduction

```sh
# on strix-2, as the unprivileged user:
podman build -t s3-llama-bench:latest -f scripts/bench/llama.cpp/Containerfile .
scripts/bench/llama.cpp/run.sh -m /models/qwen4-35b-a3b/…-00001-of-00002.gguf \
    -p 512 -n 128 -b 1 -ub 1 -r 3 -o csv | tee /tmp/s3-bench-container.csv
python3 scripts/bench/parse_llama_bench.py /tmp/s3-bench-container.csv
python3 scripts/bench/roofline.py --gguf shard1.gguf --gguf shard2.gguf \
    --bandwidth-gbs 224.29
```