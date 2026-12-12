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
