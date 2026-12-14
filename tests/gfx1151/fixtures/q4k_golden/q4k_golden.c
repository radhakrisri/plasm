// Golden Q4_K dequant dumper.
//
// Reads raw Q4_K super-block bytes (a multiple of 144 B) from argv[1],
// dequantizes with ggml's dequantize_row_q4_K — llama.cpp pinned at
// 1579b02545274244eb159d204218d8dfab37baf0 in the eval-qwen-llama image
// on strix-2 — and writes the raw little-endian f32 values (256 per
// 144 B block) to argv[2].
//
// Build + run inside the image (see generate.sh):
//   gcc -O2 -I/opt/llama.cpp/ggml/src -I/opt/llama.cpp/ggml/include \
//       -o /tmp/q4k_golden q4k_golden.c /opt/llama.cpp/ggml/src/ggml-quants.c -lm
//
// The fixture bytes it produces pin parity/ref.py's dequant_q4_k_row;
// the layout is NEVER hand-decoded — ggml-quants.c is the source of truth.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "ggml.h"
#include "ggml-quants.h"

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: %s in.q4k.bin out.ref.f32.bin\n", argv[0]);
        return 2;
    }
    FILE *fi = fopen(argv[1], "rb");
    if (!fi) { perror("open in"); return 1; }
    fseek(fi, 0, SEEK_END);
    long n = ftell(fi);
    fseek(fi, 0, SEEK_SET);
    if (n <= 0 || n % 144 != 0 || sizeof(block_q4_K) != 144) {
        fprintf(stderr,
                "bad input size %ld (multiple of 144 required; "
                "sizeof(block_q4_K)=%zu)\n", n, sizeof(block_q4_K));
        return 1;
    }
    uint8_t *buf = malloc((size_t)n);
    if (!buf || fread(buf, 1, (size_t)n, fi) != (size_t)n) { perror("read"); return 1; }
    fclose(fi);

    const int64_t k = (n / 144) * 256; /* QK_K = 256 elements per block */
    float *y = malloc((size_t)k * sizeof(float));
    if (!y) { perror("malloc"); return 1; }
    dequantize_row_q4_K((const block_q4_K *)buf, y, k);

    FILE *fo = fopen(argv[2], "wb");
    if (!fo) { perror("open out"); return 1; }
    if (fwrite(y, sizeof(float), (size_t)k, fo) != (size_t)k) { perror("write"); return 1; }
    fclose(fo);
    fprintf(stderr, "q4k_golden: %ld bytes -> %lld f32 values\n", n, (long long)k);
    return 0;
}