#!/bin/sh
# Reproduce the Q5_K golden fixtures (run on strix-2, which has both the
# model and the pinned eval-qwen-llama image).
#
#   1. extract real Q5_K rows from the model (host python3, repo checkout)
#   2. dequantize them with ggml's dequantize_row_q5_K inside the image
#
# llama.cpp commit: 1579b02545274244eb159d204218d8dfab37baf0 (pinned in the
# image).  Regenerating must produce byte-identical *.ref.f32.bin files
# (manifest.json records sha256 of the raw inputs).
set -euo pipefail
cd "$(dirname "$0")"

# 1. raw rows from the real model (read-only)
python3 extract_rows.py .

# 2. golden dequant via ggml, inside the pinned image
podman run --rm --entrypoint sh \
    -v "$PWD:/fix:ro" -v "$PWD:/out" \
    localhost/eval-qwen-llama -c '
        set -eu
        # ggml-quants.c compiled from the pinned source FIRST (its
        # dequantize_row_q5_K is the golden); support symbols (ggml_abort,
        # ggml_type_size, ...) come from the prebuilt libggml-base.a in the
        # image (nm shows all symbols live in -base, not libggml.a).
        gcc -O2 -I/opt/llama.cpp/ggml/src -I/opt/llama.cpp/ggml/include \
            -o /tmp/q5k_golden /out/q5k_golden.c \
            /opt/llama.cpp/ggml/src/ggml-quants.c \
            /opt/llama.cpp/build/ggml/src/libggml-base.a -lm -lpthread -lstdc++
        for f in /fix/row_*.q5k.bin; do
            b=$(basename "$f" .q5k.bin)
            /tmp/q5k_golden "$f" "/out/$b.ref.f32.bin"
        done'

# 3. record the reference dumps sha256 in the manifest (reproducibility)
python3 - <<'PY'
import hashlib, json
from pathlib import Path
m = json.loads(Path("manifest.json").read_text())
for row in m["rows"]:
    p = Path(row["ref_file"])
    row["ref_sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()
Path("manifest.json").write_text(json.dumps(m, indent=2) + "\n")
print("manifest.json: ref sha256 recorded")
PY
echo "fixtures regenerated"