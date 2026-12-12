# F4-host experiment log (task ctx_6a1352896335)

Host driver for Qwen4-35B-A3B decode on gfx1151 (Strix Halo). One entry per
thing verified **by running it**: hypothesis → exact command → real output
(red first, then green) → conclusion. Hosts: workstation (offline tests)
and **strix-2** (GPU / real model, always under `flock /srv/plasm/gpu.lock`).

---

## E1 — M1 placement plan: red (test fails before implementation)

**Hypothesis:** a placement planner over the two UD-Q4_K_M shards can give
every tensor a 256-B-aligned GTT offset with arena total == summed aligned
tensor bytes. The test must fail first because `engine/placement.py` does
not exist yet.

**Command (workstation):**

    python3 -m unittest tests.gfx1151.test_qwen4_engine -v

**Output (red):**

    $ python3 -m unittest tests.gfx1151.test_qwen4_engine -v
    ...
    ModuleNotFoundError: No module named 'kernels.gfx1151.qwen4.engine'
    ...
    Ran 4 tests in 0.002s
    FAILED (errors=4)

**Conclusion:** test harness imports the (not-yet-existing) engine package
and fails for the right reason. Implementation next; green output appended
below once it passes.

**Output (green, after `engine/placement.py` landed):**

    $ python3 -m unittest tests.gfx1151.test_qwen4_engine -v
    ...
    Ran 4 tests in 0.002s
    OK

**Conclusion:** placement plan gives every tensor a 256-B-aligned,
non-overlapping GTT offset; arena total == summed aligned tensor bytes;
stable shard/tensor order; per-tensor sizes exactly the GGUF bytes.

---

## E2 — M1 on the real UD-Q4_K_M shards (strix-2)

**Hypothesis:** the offline placement rules hold on the real model: both
shards parse (u64 dims), every tensor fits inside its own shard file, and
the arena covers all 912 tensors.

**Command (strix-2, no GPU touched — parse only):**

    rsync -a --delete --exclude .git --exclude build ./ strix-2:~/work/ctx_6a1352896335/
    ssh strix-2 'cd ~/work/ctx_6a1352896335 && PLASM_MODEL_DIR=/srv/plasm/models python3 - <<EOF ...'
    # plan_placement(m.shards); assert alignment, sum(nbytes)==raw, tensors fit shards

**Output:**

    shards: 2 tensors: 912
    PlacementPlan(tensors=912, total=35173587968 bytes (32.76 GiB), align=256)
    raw tensor bytes: 35173580288 (32.758 GiB)
    PLACEMENT PLAN OK on real shards
    all tensors fit inside their shards

Type histogram cross-check vs `ls -l` (23,664,328,800 + 11,520,258,240 B on
disk = 32.77 GiB incl. header/KV/vocab): IQ4_NL 10.72 GiB (the single PLE
table, shard 2), Q5_K 9.12 GiB, Q4_K 6.75 GiB, Q8_0 2.24 GiB, IQ4_XS
2.13 GiB, Q6_K 1.64 GiB, rest < 0.1 GiB each.

**Conclusion:** M1 done. The GTT arena for all weights is 32.76 GiB — fits
strix-2's 122 GiB RAM; GTT (not VRAM) confirmed as the only option.

---

## E3 — M2 buffer plan from qwen4_consts.inc

**Hypothesis:** the 640 MiB state BO layout (GDN state, conv states, KV
cache, activations, logits) can be planned by parsing the real
`kernels/gfx1201/qwen4/qwen4_consts.inc` `%define`s for offsets and
deriving every region's byte size from the parsed arch constants; regions
must be non-overlapping and fit the BO with the .inc's slack.

**Command (workstation):**

    python3 -m unittest tests.gfx1151.test_qwen4_engine.TestBufferPlan -v

**Output (red, before engine/buffers.py):**

    Ran 4 tests in 0.001s
    FAILED (errors=4)   # ModuleNotFoundError: ...engine.buffers

**Output (green, after implementation):**

    Ran 8 tests in 0.009s
    OK

**Conclusion:** offsets come from the real .inc (no copied constants to
drift); sizes derive from Q4_* arch constants (30 GDN layers = 40 - 40/4,
KV = 11 slots * 2048 * 2 * 256 * 4 B, logits = 6 * 248320 * 4 B); all 50+
regions verified non-overlapping inside ST_TOTAL_SIZE = 0x28000000.

---

## E4 — M3 tokenizer vs llama.cpp ids (strix-2) — IN PROGRESS at pause

**Hypothesis:** a stdlib-only BPE tokenizer replicating llama.cpp
pre=qwen4 (QWEN35 regex + ignore_merges whole-word fast path + merge-rank
BPE, clean_spaces=false) reproduces llama.cpp token ids exactly.

**Commands (strix-2):**

    # built llama-tokenize v1.1.1 from /opt/llama.cpp inside
    # localhost/eval-qwen-llama:latest (CPU-only cmake, ~4 min):
    ./llama-tokenize -m /srv/plasm/models/qwen4-35b-a3b/...-00001-of-00002.gguf \
        -p "<text>" --ids --no-bos
    # fixture generator: kernels/gfx1151/qwen4/engine/gen_tokenizer_fixture.py
    # (emits tests/gfx1151/qwen4_tokenizer_fixture.py: 16 tokens, 72 competing
    #  merges, 6 cases with measured ids)

**Output (measured ground truth):**

    " the"              -> [279]                  ('Ġthe')
    "hello world"       -> [14556, 1814]          ('hello','Ġworld')
    "Unbelievable"      -> [1743, 30754, 23017]   ('Un','belie','vable')
    "42"                -> [19, 17]               ('4','2')
    "  indented   text" -> [220, 1214, 15397, 256, 1414]
                                               ('Ġ','Ġind','ented','ĠĠ','Ġtext')
    "The cat sat"       -> [760, 7993, 7338]      ('The','Ġcat','Ġsat')

**Output (workstation, after tokenizer.py):**

    Ran 12 tests in 0.015s
    FAILED (failures=1, errors=2)

**Open problem (the resume point):** encode() matches 4/6 cases but for
"  indented   text" my BPE merges (Ġ,Ġ) at rank 0 first, while llama.cpp
emits 'Ġ' + 'Ġind' + 'ented' + 'ĠĠ' + 'Ġtext'. Also pretokenize returns a
spurious extra '!' for "hello,\u0120world!" (my D-alternative fallback
double-emits). Suspects, in order:
  1. find_bpe_rank direction/semantics in llama-vocab.cpp (GGUF merge list
     order vs rank value) — check how merges are inserted into the rank map;
  2. llama's priority queue comparator ties on equal rank (`l.left > r.left`
     -> leftmost first, mine matches) and stale-bigram validity check
     (`left.n + right.n != bigram.size`) — re-derive exact pop order;
  3. my pretokenize D-alternative `for/else` control flow bug (the trailing
     '!' case) — the `else` clause runs even after a successful D match in
     some paths; restructure.
Fix tokenizer.py until `python3 -m unittest tests.gfx1151.test_qwen4_engine`
is 12/12 green, then rerun the strix-2 real-vocab round-trip over ~12
strings (incl. multiline/punctuation) vs llama-tokenize, log as E5, commit.

---

## E5 — M3 resolved: the missing stage is GPT-2 byte encoding (measure, don't simulate)

Coordinator directive (msg_7e09c7b3cca7 / msg_6b2ab9a93246): ground truth
must come from running llama.cpp / the real regex on strix-2, not from
hand-simulation. Every claim below was measured or read from the pinned
source (`/opt/llama.cpp`, v1.1.1, inside `localhost/eval-qwen-llama:latest`).

**1. Pretokenizer validated against the real regex.** The QWEN35 path uses
a hand-written splitter (`unicode_regex_split_custom_qwen35`,
src/unicode.cpp:766-932), so the regex string alone is not authoritative —
but the splitter implements it. Cross-checked `pretokenize()` (stdlib
`unicodedata` classes) against Python `regex` 2026.12.10 running the raw
QWEN35 pattern on strix-2:

    ssh strix-2 'podman run --rm --entrypoint /bin/bash \
      localhost/eval-qwen-llama:latest -lc "pip install --break-system-packages -q regex; python3 probe.py"'
    # 12 probes incl. "  indented   text", "don't stop", "wait — what?!",
    # "naïve café", "end\n", "a   b", "a  !"  -> all matched (OK)

One test expectation was wrong, not the code: `pretokenize("a  !")` is
`["a", " ", " !"]` (the `" !"` comes from the D branch's optional-space
prefix), fixed in `tests/gfx1151/test_qwen4_engine.py`.

**2. Merge-rank semantics.** `load_bpe_ranks` builds the map with
`bpe_ranks.emplace(key, i)` — first occurrence of a pair wins, rank =
index in the GGUF merges array. Port uses `dict.setdefault`.

**3. The real BPE is a queue, not the classic loop.**
`llm_tokenizer_bpe_session::tokenize()` (llama-vocab.cpp:732-800) pops ONE
bigram at a time from a priority queue (comparator at :270-276: rank asc,
then left index asc) and skips stale entries (`left.n + right.n !=
bigram.size`). Symbols are spans into the word (`text` pointer + `n`);
a merge grows the left span (`left_symbol.n += right_symbol.n`), so the
left symbol's current text becomes the concatenation. My first port kept
explicit symbol text and forgot to concatenate on merge — measured
symptom: BPE("Ġthe") fired (Ġ,t)@3, (Ġ,h)@48, (Ġ,e)@122 and collapsed to
['Ġ']. Fixed: `ls[0] += rs[0]` on merge.

**4. The missing stage: per-pretoken byte encoding.** Measured directly:

    ./llama-tokenize -m <model> -f <file> --ids --no-bos
    "\n"      -> [198]   vocab[198] = 'Ċ'  (U+010A)
    "\t"      -> [197]   vocab[197] = 'ĉ'  (U+0109)
    "\r"      -> [201]   vocab[201] = 'č'  (U+010D)
    "naïve"   -> [3267, 36328, 571] = 'na' 'Ã¯' 've'   <- byte-encoded!
    "你好 world" -> [109266, 1814], vocab[109266] = 'ä½łå¥½'

Source confirms why: `escape_whitespaces = false` for ALL BPE models
(llama-vocab.cpp:2455 — qwen4 does not re-enable it), so spaces are NOT
escaped to a metaspace char before splitting; and the QWEN35 pre-type does
not set `byte_encode = false` (only gemma4/sarvam/mmbert/soprano/whitespace
do), so `unicode_regex_split(..., byte_encode=true)` runs every pretoken
through `unicode_byte_encoding_process()` (unicode.cpp:210, 1847):
printable bytes (0x21-0x7E, 0xA1-0xAC, 0xAE-0xFF) stay themselves, every
other byte maps to U+0100+n in ascending byte order. That is exactly
' '→'Ġ', '\n'→'Ċ', 'ï'→'Ã¯', '你'→'ä½ł'. Verified the whole vocab lives in
this space: 0 of 248,320 token strings contain a codepoint above U+0143,
and 0 duplicate token strings (so first-wins vs last-wins lookup is moot).

Pipeline now implemented (and measured end-to-end): split RAW text with
the QWEN35 splitter → byte-encode each pretoken → ignore_merges fast path
(whole encoded pretoken in vocab → one symbol, llama-vocab.cpp:741) →
queue BPE over codepoints with real full-table ranks → `token_to_id`.
Decode = `llama_decode_text()` (llama-vocab.cpp:3799): map every codepoint
back through the byte table, concatenate bytes, UTF-8 decode.

**5. Fixture regenerated with real ranks on strix-2.** The old fixture's
subset merges carried subset-index ranks, which is only valid for the
classic merge-all loop; the queue algorithm needs real full-table ranks.
`gen_tokenizer_fixture.py` now (a) measures ids with llama-tokenize for 14
cases (incl. newline, tab-free punctuation, em-dash, CJK-free edge shapes,
`line1\nline2`), (b) runs true queue-BPE over the FULL 247,587-entry table,
emitting (real rank, "a b") for fired merges plus every chain-adjacent pair
at fire time, (c) asserts subset-BPE-with-real-ranks reproduces both the
full-table symbols and the llama.cpp ids per case:

    ssh strix-2 'cd ~/work/ctx_1732bdb7f3bb && \
      PYTHONPATH=. python3 kernels/gfx1151/qwen4/engine/gen_tokenizer_fixture.py'
    fixture written: 39 tokens, 138 merges, 14 cases

(The old `llama-tokenize` build is kept at ~/work/ctx_6a1352896335 per
coordinator directive until the fixture is final — it is final now; the
binary was also copied into ~/work/ctx_1732bdb7f3bb for regeneration runs.
Note: `rsync --delete` from the workstation wipes it — re-copy after sync.)

**Red → green (workstation):**

    # before (old fixture, compressed ranks, no byte encoding):
    Ran 12 tests in 0.030s
    FAILED (errors=2)   # ValueError: token 'U' (word 'Unbelievable') not in vocab
                        # + encode_matches_llama_cpp_ids

    # after (byte encoding + span-merge fix + regenerated fixture):
    $ python3 -m unittest tests.gfx1151.test_qwen4_engine -v
    Ran 12 tests in 0.016s
    OK

**Conclusion:** M3 done — the stdlib tokenizer now reproduces llama.cpp
v1.1.1 pre=qwen4 ids exactly on all 14 measured cases, with the fixture
carrying real full-table ranks. The decisive measurement was the control
-char probe ('\n'→'Ċ'): it exposed the byte-encoding stage that the
metaspace-escape assumption had been masking.

## E6 — M4 dispatch graph: 1157 sites, the k_touch stub, and a workgroup-launch-bound overhead

**Goal.** Issue #10 asks for a host driver that mirrors `qwen4_forward_token`
dispatch-for-dispatch, runs one decode step's graph with trivial "touch"
kernels against real arena/kernarg addresses, and reports dispatches/token
plus pure dispatch overhead µs/token. This entry records the machine-derived
dispatch count, the stub kernel's two encoding bugs (and the `llvm-mc` proof
that fixed them), and the measured overhead with a launch-vs-packet
attribution. All GPU runs on strix-2 under `flock /srv/plasm/gpu.lock`.

**1. The dispatch count is 1157, not 1158 — derived from source.**
Issue #10's note assumed 8 PLE sites; a mechanical re-count of
`kernels/gfx1201/qwen4/main.asm` (2933 lines) gives **1157**. The count is
not hand-tallied: `kernels/gfx1151/qwen4/engine/graph.py` parses the
dispatch sites (ENQ macros + `run_*` helper calls) out of `main.asm`, walks
the `qwen4_forward_token` region structure, and asserts a per-region
invariant (`sites_added == n_enq + n_call + 4*n_hc_mix`); `run_hc_mix` is
expanded as a composite helper (3 ENQ + 2 `run_gemv_q8` = 5 sites).

    prologue      1
    ple           7            (only il == 1)
    layer_pre    40 * 5   = 200
    gdn          30 * 5   = 150
    attn         10 * 7   =  70
    layer_post   40 * 18  = 720
    epilogue      9
    -----------------------------
    TOTAL             1157

30 GDN + 10 full-attn layers: `Q4Layer.is_full_attn` (struct offset +0xB4)
is `(il % 4 == 3)`, set in `gguf_qwen4.asm:658` (0) / `:671` (1). There is
**no FLASH_ATTN kernel** — `KSLOT_GQA_GATE_FAST` *is* the attention
computation. Per-layer site count = `28 + (2 if il%4==3) + (7 if il==1)`.

    $ python3 -m kernels.gfx1151.qwen4.engine.graph        # workstation, no GPU
    total dispatches/token: 1157
    prologue 1, ple 7, layer_pre 200, gdn 150, attn 70, layer_post 720, epilogue 9

The graph serialises to an 18520-byte binary (`GRAPH_MAGIC 0x46344831` =
'F4H1'; header `{magic, n_sites}` + one `{grid_x, block_x, lds, barrier}`
record per site) consumed by the C runner. Geometry invariants hold at every
site (0 violations): `grid_x >= block_x` and `grid_x % block_x == 0`
(`kfd_enqueue` uses a hardware `div`), `block_x ∈ {32,128,256}`,
`lds ∈ {0,1024,2048,3072}`. Total **1,010,098 workgroups / 33,722,112
threads** per token (the LM head alone is 62080 workgroups).

**2. The stub kernel `k_touch.asm` — two encoding bugs that `llvm-mc` caught.**
Each site enqueues one trivial gfx1151 kernel built from
`toolchain/rdna35_gfx11.inc` macros (descriptor `RDNA4_KERNEL_DESC
256,16,0,2,0,0x80`; entry_off=256 is REQUIRED for the 256-byte COMPUTE_PGM
alignment). Workgroup 0 only stores the per-dispatch tag into its scratch
dword, so the host can verify dispatch completion without the 33.7M
stores/token a full-geometry RMW would generate. The first version hung the
queue (`rptr` stuck at 0, no kernel-log fault); two independent bugs, both
found by diffing the nasm-assembled bytes against
`llvm-mc -triple=amdgcn -mcpu=gfx1151`:

  (a) **immediate vs register.** `R4_S_MOV_B32_LIT 3, 0x75` loads the
      *constant* `0x75`, so the "workgroup 0?" guard compared a constant and
      was never true. The gfx1201 qwen4 idiom to read workgroup_id_x is the
      register form `R4_S_MOV_B32 3, S_TTMP9` (SGPR 117 = ttmp9), used by
      every gfx1201 kernel (`k_gemv_f32.asm:19`, `k_moe_dn_q5k_b128.asm:72`,
      …). Golden: `s_mov_b32 s3, ttmp9` → `BE830075` (reg read) vs the
      `_LIT` form `BE8300FF` (immediate).

  (b) **branch-offset field.** The hand-rolled
      `dd 0xBFA10000 | ((.skip - $) & 0xFFFF)` treated the `s_cbranch_scc0`
      field as a raw *byte* offset; the hardware field is a *dword* offset
      relative to the next instruction. Pinned with an object file (never
      `-show-encoding`, which leaves `fixup_si_sopp_br` unresolved):

          llvm-mc … -filetype=obj probe.s -o probe.o
          llvm-objdump -d --mcpu=gfx1151 probe.o
          s_cbranch_scc0 8   // 0000: BFA10008 <.text+0x24>   ; 4 + 8*4 = 0x24

      i.e. `target = (branch_pc + 4) + (field << 2)`. The `R4_S_CBRANCH_SCC0`
      macro's `((target - ($ + 4)) >> 2)` computes exactly this and is
      correct; the hand-rolled literal (field 48) aimed the branch ~190 bytes
      past the 84-byte kernel, so every taken branch fetched garbage and hung
      the wave. Fix: use the macro.

Final kernel (64 bytes), verified byte-identical to `llvm-mc` and by
`rdna.py`:

    s_load_b32 s2, s[0:1], 0x8        ; F4000080 F8000008   s2 = tag
    s_load_b64 s[0:1], s[0:1], null   ; F4040000 F8000000   s[0:1] = scratch
    s_mov_b32 s3, ttmp9               ; BE830075            s3 = workgroup_id_x
    s_waitcnt lgkmcnt(0)              ; BF89FC07
    s_cmp_eq_u32 s3, 0                ; BF068003
    s_cbranch_scc0 .skip              ; BFA10007 -> .skip   (field 7)
    v_mad_u32_u24 v0, v0, 4, s0       ; D60B0000 00010900   v0 = tid*4 + lo
    v_mad_u32_u24 v1, v0, 0, s1       ; D60B0001 00050100   v1 = hi
    v_mov_b32_e32 v3, s2              ; 7E060202            v3 = tag
    global_store_b32 v[0:1], v3, off  ; DC6A0000 007C0300   scratch[tid] = tag
    s_endpgm                          ; BFB00000

    $ make -C kernels/gfx1151/qwen4 verify   # strix-2, GPU-free
    RDNA VERIFY PASS: k_touch.bin (64 bytes, 0 invalid instructions on gfx1151)

**3. The runner `stub_runner.c` and the measured overhead.** A zero-libc C
runner (`gcc -nostdlib -static`, hand-written asm `_start` that aligns the
stack before `call run_main`) links `kfd.o`, `kfd_init`s, and `kfd_alloc`s
one `KFD_ALLOC_GTT_EXEC` arena: code at +0, kernarg slots at +0x10000, and a
pre-zeroed 1 KiB scratch region per dispatch after the kernargs. Each
dispatch *d* gets kernarg `{scratch_ptr, tag = 0x51000000 + d}`; the timed
loop enqueues one dispatch per site and `kfd_sync`s once per step
(`CLOCK_MONOTONIC`, syscall 228), then verifies `scratch(d)[tid] == tag(d)`
for `tid < block_x` and `0` beyond. Bisecting the original hang by swapping
the kernel blob proved the KFD setup correct (`stub_runner` against the
golden `k_smoke.bin` completed with a verify mismatch, exit 6, not a
timeout), isolating the fault to `k_touch`.

    $ cd kernels/gfx1151/qwen4
    $ flock /srv/plasm/gpu.lock timeout 300 \
        ./build/stub_runner build/graph.bin build/k_touch.bin 64
    F4H_STUB sites=1157 steps=64 dispatches=74048 \
        us_per_token_median=27823 us_per_dispatch=24 total_ms=1780 verify=OK

**1157 dispatches/token at ~27.8 ms/token (median of 64 tokens), ~24 µs per
dispatch amortised.** To attribute that, a minimal-geometry graph (same 1157
dispatches, one workgroup each = 1157 workgroups total) was measured:

    $ flock /srv/plasm/gpu.lock timeout 300 \
        ./build/stub_runner /tmp/graph_min.bin build/k_touch.bin 64
    F4H_STUB sites=1157 steps=64 dispatches=74048 \
        us_per_token_median=114 us_per_dispatch=0 total_ms=8 verify=OK

Two-point decomposition (dispatch packet cost D, workgroup-launch cost W):

    1157·(D + W)          =    114 µs        (minimal: 1157 wg)
    1157·D + 1010098·W    =  27823 µs        (real:  1,010,098 wg)
    =>  W ≈ 27.5 ns/workgroup  (~36M wg/s)   -> 27.7 ms/token  (99.7%)
        D ≈ 71  ns/dispatch                    -> 0.08 ms/token ( 0.3%)

**The stub-graph overhead is workgroup-launch bound, not packet bound.** The
CP retires ~36M workgroups/s, and this architecture launches ~1M
workgroups/token, so ~27.7 ms of the ~27.8 ms is pure launch throughput; the
enqueue/packet path is only ~82 µs/token. A real decode step pays this same
launch cost *on top of* its actual compute, so 27.8 ms/token is the
dispatch-overhead floor for the F4 geometry, and the per-dispatch mechanism
itself is essentially free by comparison.

**Red → green (workstation, offline; synthetic data only).**

    # red (no engine.graph yet):
    $ python3 -m unittest tests.gfx1151.test_qwen4_engine.TestDispatchGraph
    Ran 0 tests ... FAILED (errors=1)   # ModuleNotFoundError: engine.graph

    # green:
    $ python3 -m unittest tests.gfx1151.test_qwen4_engine
    Ran 24 tests in 0.074s
    OK

**Conclusion:** M4 done — the dispatch graph is machine-derived (1157 sites,
correcting the note's 1158), the stub kernel is pinned byte-for-byte against
`llvm-mc` on gfx1151, and the measured dispatch overhead is ~27.8 ms/token,
~99.7% of which is workgroup-launch throughput rather than per-dispatch
packet cost.