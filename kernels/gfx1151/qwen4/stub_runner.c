/* ============================================================================
 * kernels/gfx1151/qwen4/stub_runner.c - F4-host M4 dispatch-graph runner
 * (gfx1151 / strix-2, zero-libc, links ../build/kfd.o)
 *
 * Usage: stub_runner <graph.bin> <k_touch.bin> <ndisp> [flags]
 *
 *   flags      optional comma-separated list (F5a M2):
 *                nocheck — skip the scratch verify pass (for kernels that
 *                          store nothing, e.g. k_empty);
 *                cached  — allocate the arena without KFD_MEM_UNCACHED
 *                          (cached GTT CPU mapping; GPU side unchanged);
 *                onescr  — every dispatch's kernarg scratch_ptr points at
 *                          the SAME scratch region (F5a E6: discriminates
 *                          scratch page-spread/TLB from store latency);
 *                          implies nocheck (tags would overwrite).
 *   graph.bin    one decode step's dispatch sequence, written by
 *                `python3 -m kernels.gfx1151.qwen4.engine.graph --bin ...`
 *                Layout: u32 magic 'F4H1', u32 n_sites, then n_sites records
 *                of {u32 grid_x, u32 block_x, u32 lds, u32 barrier}.
 *   k_touch.bin  the stub kernel blob (descriptor + gfx1151 machine code).
 *   ndisp        number of decode steps to run (1..1024); each step enqueues
 *                all n_sites dispatches and waits on one kfd_sync.
 *
 * What it measures (issue #10 M4): the dispatch graph of one Qwen4 decode
 * step (1157 dispatches/token, derived mechanically from gfx1201
 * kernels/gfx1201/qwen4/main.asm by engine/graph.py) executed against the
 * real KFD layer, with every site running the trivial k_touch stub kernel.
 * Reports dispatches/token and pure dispatch overhead us/token (median over
 * the ndisp per-step samples; CLOCK_MONOTONIC via raw syscall).
 *
 * Each dispatch d (global index across steps) gets:
 *   - a 16-byte kernarg slot {u64 scratch_ptr, u32 tag, u32 pad},
 *     tag = 0x51000000 + d (unique per dispatch);
 *   - a 2 KiB scratch region, PRE-POISONED (0xDEADBEEF) through the CPU
 *     mapping so an unwritten dword is distinguishable from a zero.
 * k_touch stores scratch[tid] = tag for tid < block_x in workgroup 0 only,
 * and stores workgroup_id_x (== 0 for the only writer) into the sentinel
 * dword at byte 1024 (dword 256, past any block_x <= 256 thread region).
 * After the per-step kfd_sync the host checks all three, which makes the
 * verify NON-VACUOUS (F5a E11):
 *   - scratch[tid] == tag(d)      for tid < block_x
 *   - scratch[tid] == POISON      for block_x <= tid < 256 (untouched)
 *   - scratch[256] == 0           (sentinel: only workgroup 0 may write it;
 *                                  a broken guard leaves poison -> fail,
 *                                  an all-workgroup guard leaves a nonzero
 *                                  workgroup id -> fail)
 *
 * Arena: one kfd_alloc(KFD_ALLOC_GTT_EXEC) (GTT|WRITABLE|PUBLIC|COHERENT|
 * UNCACHED|EXECUTABLE = 0xE6000002). kfd_alloc mmaps the GPU VA as a CPU
 * pointer (MAP_FIXED at the same VA), so the host reads/writes it directly.
 *   +0x0000000            code blob (k_touch: descriptor at +0, entry +256)
 *   +0x0010000 (KA_OFF)   kernarg region: D x 16 B slots, D = ndisp*n_sites
 *   align64K(KA_OFF+D*16) scratch region: D x 2048 B
 *
 * Exit codes: 0 pass; 1 usage; 2 open/read; 3 kfd_init; 4 kfd_alloc;
 *             5 kfd_enqueue/kfd_sync failure; 6 verify mismatch;
 *             7 graph too large.
 * ==========================================================================*/

typedef unsigned int  u32;
typedef unsigned long u64;
typedef long          i64;

#define GRAPH_MAGIC   0x46344831u   /* 'F4H1' */
#define KA_OFF        0x00010000u   /* kernarg region offset in arena */
#define SCRATCH_PER   2048u         /* bytes of scratch per dispatch      */
#define SCRATCH_POISON 0xDEADBEEFu  /* pre-fill value for unwritten dwords */
#define SENTINEL_DW   256u          /* dword index of the guard sentinel   */
#define MAX_SITES     16384u        /* graph.bin site-record limit    */
#define MAX_STEPS     1024u         /* ndisp limit (keeps arena < ~1.2 GiB) */

/* ---- raw syscalls (no libc) ---------------------------------------------- */
static long sys1(long n, long a)
{
    long ret;
    __asm__ volatile("syscall"
        : "=a"(ret) : "a"(n), "D"(a) : "rcx", "r11", "memory");
    return ret;
}
static long sys3(long n, long a, long b, long c)
{
    long ret;
    register long r10 __asm__("r10") = 0;
    register long r8  __asm__("r8")  = 0;
    register long r9  __asm__("r9")  = 0;
    __asm__ volatile("syscall"
        : "=a"(ret) : "a"(n), "D"(a), "S"(b), "d"(c),
          "r"(r10), "r"(r8), "r"(r9) : "rcx", "r11", "memory");
    return ret;
}
#define SYS_read          0
#define SYS_write         1
#define SYS_open          2
#define SYS_close         3
#define SYS_lseek         8
#define SYS_clock_gettime 228
#define SYS_exit_group    231
#define SEEK_SET          0
#define SEEK_END          2
#define CLOCK_MONOTONIC   1

struct timespec { i64 tv_sec; i64 tv_nsec; };

/* One dispatch site: the geometry kfd_enqueue consumes. */
struct site { u32 grid_x, block_x, lds, barrier; };

static i64 now_ns(void)
{
    struct timespec ts;
    ts.tv_sec = 0;
    ts.tv_nsec = 0;
    if (sys3(SYS_clock_gettime, CLOCK_MONOTONIC, (long)&ts, 0) < 0)
        return -1;
    return ts.tv_sec * 1000000000LL + ts.tv_nsec;
}

/* ---- kfd.o (NASM) API ----------------------------------------------------- */
extern long kfd_init(void);
extern long kfd_alloc(u64 size, u32 flags);      /* -> rax = va (0 on fail) */
extern long kfd_enqueue(u64 desc_va, u64 ka_va,
                        u32 grid_x, u32 block_x, u32 lds, u32 barrier);
extern long kfd_sync(void);                      /* < 0 on timeout */
extern void kfd_fini(void);
extern void kfd_print_str(const char *s);
extern void kfd_print_u32(const char *label, u32 value);

#define KFD_ALLOC_GTT_EXEC 0xE6000002u
#define KFD_ALLOC_GTT_EXEC_CACHED 0xE4000002u /* GTT_EXEC minus UNCACHED */

/* ---- tiny output helpers --------------------------------------------------- */
static void out(const char *s) { kfd_print_str(s); }

static void put_num(u64 v)
{
    char buf[21];
    int i = 20;
    buf[i] = 0;
    if (v == 0)
        buf[--i] = '0';
    while (v) {
        buf[--i] = (char)('0' + (v % 10));
        v /= 10;
    }
    out(&buf[i]);
}

/* ---- file helpers ---------------------------------------------------------- */

/* Read the whole file at path into buf. Returns the file size, or negative
 * on error; returns -2 if the file is larger than max. */
static long read_whole(const char *path, void *buf, long max)
{
    long fd = sys3(SYS_open, (long)path, 0 /*O_RDONLY*/, 0);
    long sz, total;
    if (fd < 0)
        return -1;
    sz = sys3(SYS_lseek, fd, 0, SEEK_END);
    if (sz < 0 || sz > max) {
        sys1(SYS_close, fd);
        return -2;
    }
    sys3(SYS_lseek, fd, 0, SEEK_SET);
    total = 0;
    while (total < sz) {
        long n = sys3(SYS_read, fd, (long)buf, sz - total);
        if (n <= 0)
            break;
        total += n;
    }
    sys1(SYS_close, fd);
    return total == sz ? sz : -3;
}

/* ---- main ------------------------------------------------------------------ */

static unsigned char graphbuf[8 + (long)MAX_SITES * 16]; /* whole graph.bin */
static unsigned char blob[65536];          /* k_touch.bin */
static u64 step_ns[MAX_STEPS];             /* per-step timings */

static void fail(u32 code)
{
    /* The process is exiting; the kernel reclaims the KFD fds/BOs. */
    sys1(SYS_exit_group, (long)code);
    for (;;)
        ;
}

/* ---- entry -------------------------------------------------------------- */
/* Hand-written _start: a C _start would have a gcc prologue (pushes) before
 * any inline asm could read the original %rsp, corrupting the argc/argv
 * pointers. This stub reads them before aligning the stack for the call. */
__asm__(
    ".text\n"
    ".globl _start\n"
    "_start:\n"
    "    movq (%rsp), %rdi\n"      /* argc */
    "    leaq 8(%rsp), %rsi\n"     /* argv */
    "    andq $-16, %rsp\n"        /* 16-byte align for the SysV call */
    "    call run_main\n"
    "1:  jmp 1b\n"
);

void run_main(int argc, char **argv)
{
    struct site *sites;
    u32 n_sites, ndisp;
    u32 alloc_flags = KFD_ALLOC_GTT_EXEC;
    int nocheck = 0;
    int onescr = 0;
    long gsz;
    long blob_sz;
    u64 d, i, D, arena_sz, ka_bytes, scr_bytes, scr_off;
    u64 arena, ka_va, scr_va;
    u32 step, site;
    i64 t0, t1;
    u64 total_ns, med_ns;

    if (argc < 4) {
        out("usage: stub_runner <graph.bin> <k_touch.bin> <ndisp> [flags]\n");
        sys1(SYS_exit_group, 1);
        return;
    }

    /* -- graph.bin: header {u32 magic 'F4H1', u32 n_sites} + records -- */
    gsz = read_whole(argv[1], graphbuf, (long)sizeof(graphbuf));
    if (gsz < 8)
        fail(2);
    {
        u32 *hdr = (u32 *)graphbuf;
        if (hdr[0] != GRAPH_MAGIC)
            fail(7);
        n_sites = hdr[1];
        if (n_sites == 0 || n_sites > MAX_SITES)
            fail(7);
        if (gsz != 8 + (long)n_sites * 16)
            fail(7);
    }
    sites = (struct site *)(graphbuf + 8);

    /* -- ndisp -- */
    {
        u64 v = 0;
        const char *p = argv[3];
        if (*p < '0' || *p > '9')
            fail(1);
        while (*p >= '0' && *p <= '9') {
            v = v * 10 + (u32)(*p - '0');
            p++;
            if (v > MAX_STEPS)
                fail(1);
        }
        ndisp = (u32)v;
        if (ndisp < 1)
            fail(1);
    }

    /* -- optional flags (argv[4]): nocheck, cached -- */
    if (argc >= 5) {
        const char *p = argv[4];
        for (;;) {
            const char *comma;
            long n;
            if (p[0] == '\0')
                break;
            comma = p;
            while (*comma && *comma != ',')
                comma++;
            n = comma - p;
            if (n == 7 && p[0]=='n' && p[1]=='o' && p[2]=='c' &&
                p[3]=='h' && p[4]=='e' && p[5]=='c' && p[6]=='k')
                nocheck = 1;
            else if (n == 6 && p[0]=='c' && p[1]=='a' && p[2]=='c' &&
                     p[3]=='h' && p[4]=='e' && p[5]=='d')
                alloc_flags = KFD_ALLOC_GTT_EXEC_CACHED;
            else if (n == 6 && p[0]=='o' && p[1]=='n' && p[2]=='e' &&
                     p[3]=='s' && p[4]=='c' && p[5]=='r')
                onescr = 1;
            else
                fail(1);
            if (*comma == '\0')
                break;
            p = comma + 1;
        }
    }

    /* -- k_touch.bin -- */
    blob_sz = read_whole(argv[2], blob, (long)sizeof(blob));
    if (blob_sz <= 0)
        fail(2);

    /* -- KFD init + arena -- */
    if (kfd_init() < 0)
        fail(3);

    D = (u64)ndisp * n_sites;
    ka_bytes = D * 16;
    scr_bytes = D * SCRATCH_PER;
    scr_off = (KA_OFF + ka_bytes + 0xFFFF) & ~0xFFFFULL;
    arena_sz = scr_off + scr_bytes + 0x10000;
    arena_sz = (arena_sz + 0xFFFF) & ~0xFFFFULL;
    arena = (u64)kfd_alloc(arena_sz, alloc_flags);
    if (arena == 0)
        fail(4);

    /* -- stage code blob at arena+0 -- */
    {
        unsigned char *dst = (unsigned char *)arena;
        for (i = 0; i < (u64)blob_sz; i++)
            dst[i] = blob[i];
    }

    /* -- poison the scratch region (CPU mapping of the GTT VA) so that an
     * unwritten dword fails verify instead of looking like a zero -- */
    scr_va = arena + scr_off;
    {
        u64 *z = (u64 *)scr_va;
        u64 nq = scr_bytes / 8;
        u64 p64 = (u64)SCRATCH_POISON | ((u64)SCRATCH_POISON << 32);
        for (i = 0; i < nq; i++)
            z[i] = p64;
    }

    /* -- fill kernarg slots -- */
    if (onescr)
        nocheck = 1; /* all dispatches share one scratch region */
    ka_va = arena + KA_OFF;
    {
        u64 *ka = (u64 *)ka_va;
        for (d = 0; d < D; d++) {
            ka[d * 2]             = scr_va + (onescr ? 0 : d * SCRATCH_PER);
            ((u32 *)ka)[d * 4 + 2] = 0x51000000u + (u32)d;    /* tag */
            ((u32 *)ka)[d * 4 + 3] = 0;                        /* pad */
        }
    }

    /* -- timed dispatch loop: one full graph per step, one sync per step -- */
    total_ns = 0;
    for (step = 0; step < ndisp; step++) {
        t0 = now_ns();
        if (t0 < 0)
            fail(5);
        for (site = 0; site < n_sites; site++) {
            d = (u64)step * n_sites + site;
            if (kfd_enqueue(arena, ka_va + d * 16,
                            sites[site].grid_x, sites[site].block_x,
                            sites[site].lds, sites[site].barrier) < 0)
                fail(5);
        }
        if (kfd_sync() < 0)
            fail(5);
        t1 = now_ns();
        if (t1 < 0)
            fail(5);
        step_ns[step] = (u64)(t1 - t0);
        total_ns += step_ns[step];
    }

    /* -- median of per-step samples (insertion sort; ndisp <= 1024) -- */
    for (i = 1; i < ndisp; i++) {
        u64 key = step_ns[i];
        u64 j = i;
        while (j > 0 && step_ns[j - 1] > key) {
            step_ns[j] = step_ns[j - 1];
            j--;
        }
        step_ns[j] = key;
    }
    med_ns = step_ns[ndisp / 2];

    /* -- verify (non-vacuous, F5a E11): scratch(d)[tid] == tag(d) for
     * tid < block_x, POISON for block_x <= tid < 256, and the sentinel
     * dword (byte 1024) == 0: only workgroup 0 stores, and it stores its
     * own workgroup_id_x (0) there.  A guard that admits every workgroup
     * leaves a nonzero id (or poison, for the pre-F5a kernel that never
     * wrote the sentinel); a guard that admits none leaves poison. -- */
    if (nocheck)
        goto report;
    for (d = 0; d < D; d++) {
        u32 *scr = (u32 *)(scr_va + d * SCRATCH_PER);
        u32 want;
        site = (u32)(d % n_sites);
        want = 0x51000000u + (u32)d;
        for (i = 0; i < sites[site].block_x; i++) {
            if (scr[i] != want) {
                out("stub_runner: verify mismatch at dispatch ");
                put_num(d);
                out(" tid ");
                put_num(i);
                out(": got ");
                put_num(scr[i]);
                out(" want ");
                put_num(want);
                out("\n");
                fail(6);
            }
        }
        for (; i < 256; i++) {
            if (scr[i] != SCRATCH_POISON) {
                out("stub_runner: unexpected scratch[dword ");
                put_num(i);
                out("] at dispatch ");
                put_num(d);
                out(": got ");
                put_num(scr[i]);
                out(" want poison ");
                put_num(SCRATCH_POISON);
                out("\n");
                fail(6);
            }
        }
        if (scr[SENTINEL_DW] != 0) {
            out("stub_runner: guard sentinel at dispatch ");
            put_num(d);
            out(": got ");
            put_num(scr[SENTINEL_DW]);
            out(" want 0 (only workgroup 0 may store scratch[256])\n");
            fail(6);
        }
    }

    /* -- report -- */
report:
    out("F4H_STUB sites=");
    put_num(n_sites);
    out(" steps=");
    put_num(ndisp);
    out(" dispatches=");
    put_num(D);
    out(" us_per_token_median=");
    put_num(med_ns / 1000);
    out(" us_per_dispatch=");
    put_num(med_ns / n_sites / 1000);
    out(" total_ms=");
    put_num(total_ns / 1000000);
    out(nocheck ? " verify=SKIP" : " verify=OK");
    out((alloc_flags == KFD_ALLOC_GTT_EXEC_CACHED) ? " arena=cached" : "");
    out(onescr ? " onescr" : "");
    out("\n");

    kfd_fini();
    sys1(SYS_exit_group, 0);
    for (;;)
        ;
}