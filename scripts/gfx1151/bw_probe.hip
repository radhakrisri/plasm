// bw_probe.hip — S5 achievable-memory-bandwidth probe for gfx1151 (Strix Halo)
//
// Backlog: https://github.com/radhakrisri/plasm/issues/21 (S5).
// On an APU there is no discrete VRAM: device allocations live in system
// LPDDR5X (GTT), so this measures the SAME memory the Qwen4 weight stream
// reads through /dev/kfd. Run it under the GPU lock on a strix host:
//
//   rsync -a ./ strix-1:~/work/radhakrisri/s5-design/
//   ssh strix-1 'cd ~/work/radhakrisri/s5-design/scripts/gfx1151 && \
//     /opt/rocm/bin/hipcc -O3 -o /tmp/bw_probe bw_probe.hip && \
//     flock /srv/plasm/gpu.lock /tmp/bw_probe'
//
// Output is machine-readable (parsed by scripts/gfx1151/roofline.py):
//
//   BW_PROBE v1 device="<name>" arch=<gfxNNNN>
//   BW_PROBE buf_bytes=<N> iters=<N> waves_per_cu=<N>
//   BW_PROBE read_gbps=<median> read_gbps_best=<max>
//   BW_PROBE write_gbps=<median>
//   BW_PROBE copy_gbps=<median>
//   BW_PROBE done rc=0
//
// All GB/s are decimal (1e9 bytes/s).
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <vector>

#define CK(x) do { hipError_t e_ = (x);                                     \
    if (e_ != hipSuccess) {                                                 \
        fprintf(stderr, "HIP error %s:%d: %s\n", __FILE__, __LINE__,        \
                hipGetErrorString(e_)); return 1; } } while (0)

static const size_t BUF = 2ull << 30;  // 2 GiB read set (>> 32 MB LLC)

// Pure read: every thread strides through the buffer, accumulating. The
// XOR-fold is data-dependent so nothing is dead-code-eliminated, and each
// iteration touches every byte exactly once.
__global__ void k_read(const uchar4 *__restrict buf, size_t n4,
                       unsigned *sink, size_t stride_items) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned acc = 0;
    for (size_t i = tid; i < n4; i += stride_items) {
        uchar4 v = buf[i];
        acc ^= v.x + v.y + v.z + v.w;
    }
    sink[tid & 1023] = acc;
}

__global__ void k_write(uchar4 *__restrict buf, size_t n4, size_t stride_items) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    uchar4 v = make_uchar4((uchar)tid, (uchar)(tid >> 8),
                           (uchar)(tid >> 16), (uchar)(tid >> 24));
    for (size_t i = tid; i < n4; i += stride_items) buf[i] = v;
}

__global__ void k_copy(const uchar4 *__restrict src, uchar4 *__restrict dst,
                       size_t n4, size_t stride_items) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    for (size_t i = tid; i < n4; i += stride_items) dst[i] = src[i];
}

int main(int argc, char **argv) {
    int iters = (argc > 1) ? atoi(argv[1]) : 32;
    if (iters < 1) iters = 1;

    hipDeviceProp_t prop{};
    CK(hipGetDeviceProperties(&prop, 0));
    int ncu = prop.multiProcessorCount;
    int waves_per_cu = 16;  // KFD: max_waves_per_simd 16, 2 SIMD/CU
    int threads = 256;
    size_t grid = (size_t)ncu * waves_per_cu * threads / 4;  // 4 thr/item-ish
    if (grid > 1u << 20) grid = 1u << 20;

    printf("BW_PROBE v1 device=\"%s\" arch=gfx1151\n", prop.gcnArchName);
    printf("BW_PROBE buf_bytes=%zu iters=%d waves_per_cu=%d\n", BUF, iters,
           waves_per_cu);
    fflush(stdout);

    uchar4 *a = nullptr, *b = nullptr;
    unsigned *sink = nullptr;
    CK(hipMalloc(&a, BUF));
    CK(hipMalloc(&b, BUF));
    CK(hipMalloc(&sink, 1024 * sizeof(unsigned)));
    CK(hipMemset(a, 0x5A, BUF));

    size_t n4 = BUF / sizeof(uchar4);
    size_t stride_items = grid * (size_t)threads;

    // read
    std::vector<double> rd;
    for (int it = 0; it < iters; ++it) {
        hipEvent_t e0, e1;
        CK(hipEventCreate(&e0));
        CK(hipEventCreate(&e1));
        CK(hipEventRecord(e0));
        k_read<<<grid, threads>>>(a, n4, sink, stride_items);
        CK(hipGetLastError());
        CK(hipEventRecord(e1));
        CK(hipEventSynchronize(e1));
        float ms = 0;
        CK(hipEventElapsedTime(&ms, e0, e1));
        rd.push_back(BUF / (ms * 1e-3) / 1e9);
        CK(hipEventDestroy(e0));
        CK(hipEventDestroy(e1));
    }
    std::sort(rd.begin(), rd.end());
    double rd_med = rd[rd.size() / 2], rd_best = rd.back();

    // write
    std::vector<double> wr;
    for (int it = 0; it < iters; ++it) {
        hipEvent_t e0, e1;
        CK(hipEventCreate(&e0));
        CK(hipEventCreate(&e1));
        CK(hipEventRecord(e0));
        k_write<<<grid, threads>>>(b, n4, stride_items);
        CK(hipGetLastError());
        CK(hipEventRecord(e1));
        CK(hipEventSynchronize(e1));
        float ms = 0;
        CK(hipEventElapsedTime(&ms, e0, e1));
        wr.push_back(BUF / (ms * 1e-3) / 1e9);
        CK(hipEventDestroy(e0));
        CK(hipEventDestroy(e1));
    }
    std::sort(wr.begin(), wr.end());

    // copy
    std::vector<double> cp;
    for (int it = 0; it < iters; ++it) {
        hipEvent_t e0, e1;
        CK(hipEventCreate(&e0));
        CK(hipEventCreate(&e1));
        CK(hipEventRecord(e0));
        k_copy<<<grid, threads>>>(a, b, n4, stride_items);
        CK(hipGetLastError());
        CK(hipEventRecord(e1));
        CK(hipEventSynchronize(e1));
        float ms = 0;
        CK(hipEventElapsedTime(&ms, e0, e1));
        cp.push_back(2.0 * BUF / (ms * 1e-3) / 1e9);  // r+w bytes
        CK(hipEventDestroy(e0));
        CK(hipEventDestroy(e1));
    }
    std::sort(cp.begin(), cp.end());

    printf("BW_PROBE read_gbps=%.2f read_gbps_best=%.2f\n", rd_med, rd_best);
    printf("BW_PROBE write_gbps=%.2f\n", wr[wr.size() / 2]);
    printf("BW_PROBE copy_gbps=%.2f\n", cp[cp.size() / 2]);
    printf("BW_PROBE done rc=0\n");

    CK(hipFree(a));
    CK(hipFree(b));
    CK(hipFree(sink));
    return 0;
}