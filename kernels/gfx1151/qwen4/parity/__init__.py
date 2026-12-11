# kernels/gfx1151/qwen4/parity - CPU-reference parity harness for the
# gfx1151 (Strix Halo / RDNA 3.5) Qwen4 kernel family (task F3, issue #9).
#
# The harness generates test inputs from REAL GGUF tensors
# (/srv/plasm/models/qwen4-35b-a3b), computes a CPU reference in plain
# Python (stdlib only - the offline CI image has no numpy), runs the kernel
# through kernels/gfx1151/qwen4/build/k_run (raw /dev/kfd via kernels/gfx1151/
# kfd.asm), and compares within a stated tolerance.
#
# Modules:
#   gguf_tensor - minimal GGUF v3 reader with tensor DATA extraction
#                 (scripts/bench/gguf_info.py only reads the tensor table)
#   ref         - CPU quantize/dequantize + reference GEMV math
#   container   - the k_run input-file format (kernel blob + segments + kernarg)
#   run_case    - orchestrate: build container -> run k_run -> read outputs
