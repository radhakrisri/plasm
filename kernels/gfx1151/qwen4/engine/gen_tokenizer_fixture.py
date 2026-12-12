#!/usr/bin/env python3
"""Generate tests/gfx1151/qwen4_tokenizer_fixture.py from the real GGUF.

Run on strix-2 from the repo root copy. Requires ./llama-tokenize (built
from /opt/llama.cpp inside localhost/eval-qwen-llama:latest) next to the
script.  Emits a fixture with:
  * TOKENS: final token ids -> strings (real GGUF vocab ids)
  * MERGES: (real full-table rank, "sym_a sym_b") for exactly the merges
    that fire during the true queue-BPE run of CASES, plus every pair
    adjacent in the symbol chain at each fire time (so queued neighbours
    are reproduced); ranks are the REAL indices into
    tokenizer.ggml.merges, not subset positions.
  * CASES: (text -> ids) measured with llama.cpp llama-tokenize --no-bos

The generator verifies, per case, that queue-BPE over the emitted subset
with the real ranks reproduces both the full-table run and the
llama-tokenize ids.
"""
import json
import subprocess
import sys

from kernels.gfx1151.qwen4.parity import gguf_tensor
from kernels.gfx1151.qwen4.engine.tokenizer import (bpe_word, byte_decode,
                                                     byte_encode, pretokenize)

MODEL = ("/srv/plasm/models/qwen4-35b-a3b/"
         "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf")
KRUN = "./llama-tokenize"
CASES = [
    " the",
    "hello world",
    "Unbelievable",
    "42",
    "  indented   text",
    "The cat sat",
    "hello, world!",
    "line1\nline2",
    "don't stop",
    "wait \u2014 what?!",
    "na\u00efve caf\u00e9",
    "a   b",
    "end\n",
    "gpt2 uses 42 layers",
]


def main():
    g = gguf_tensor.GGUFFile(MODEL)
    merges = g.metadata["tokenizer.ggml.merges"]
    toks = g.metadata["tokenizer.ggml.tokens"]
    tok2id = {}
    for i, t in enumerate(toks):
        tok2id.setdefault(t, i)
    full_ranks = {}
    for i, m in enumerate(merges):
        parts = m.split(" ")
        if len(parts) == 2:
            full_ranks.setdefault((parts[0], parts[1]), i)

    # 1. Ground-truth ids from llama.cpp.
    tok_ids = {}
    for s in CASES:
        out = subprocess.run(
            [KRUN, "-m", MODEL, "-p", s, "--ids", "--no-bos"],
            capture_output=True, text=True, check=True)
        ids = json.loads(out.stdout.strip().splitlines()[-1])
        # GGUF vocab stores byte-encoded forms: ' ' -> Ġ, '\n' -> Ċ, etc.
        dec = byte_decode("".join(toks[i] for i in ids))
        assert dec == s, (s, dec)
        tok_ids[s] = ids

    # 2. True queue-BPE over the FULL table per pretoken.  Collect the
    #    merges that fire plus every chain-adjacent pair at fire time.
    needed = set()
    full_symbols = {}
    for s in CASES:
        for word in pretokenize(s):
            encoded = byte_encode(word)
            syms, fired = bpe_word(encoded, full_ranks)
            full_symbols[word] = (encoded, syms)
            for _rank, _l, _r, adj in fired:
                needed.add((_l, _r))
                needed.update(adj)
    needed = {p for p in needed if p in full_ranks}
    sub_ranks = {p: full_ranks[p] for p in needed}

    # 3. Verify: subset run (real ranks) == full-table run == llama ids.
    for s in CASES:
        ids = []
        for word in pretokenize(s):
            encoded = byte_encode(word)
            syms, _ = bpe_word(encoded, sub_ranks)
            assert syms == full_symbols[word][1], (s, word, syms,
                                                   full_symbols[word])
            for sym in syms:
                assert sym in tok2id, (s, word, sym)  # no byte fallback
                ids.append(tok2id[sym])
        assert ids == tok_ids[s], (s, ids, tok_ids[s])

    sel = sorted((full_ranks[p], p[0] + " " + p[1]) for p in needed)
    need_tok = sorted({i for ids in tok_ids.values() for i in ids})

    L = []
    L.append('"""F4-host M3 tokenizer fixture — GENERATED, do not edit by hand.')
    L.append('')
    L.append('Source: tokenizer.ggml.{tokens,merges} of')
    L.append('  Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf (Unsloth UD-Q4_K_M).')
    L.append('Regenerate on strix-2 with')
    L.append('  kernels/gfx1151/qwen4/engine/gen_tokenizer_fixture.py')
    L.append('(see experiments/f4h.md E4/E5).')
    L.append('')
    L.append('MERGES holds (REAL full-table rank, "sym_a sym_b") for the merges')
    L.append('that fire during the true llama.cpp queue-BPE run of CASES plus')
    L.append('every pair adjacent in the symbol chain at each fire time.  The')
    L.append('generator verified that BPE over this subset with these real')
    L.append('ranks follows the identical trajectory as the full table.')
    L.append('"""')
    L.append('')
    L.append('# token id -> token string (real GGUF vocab ids)')
    L.append('TOKENS = {')
    for i in need_tok:
        L.append(f'    {i}: {json.dumps(toks[i])},')
    L.append('}')
    L.append('')
    L.append('# (real rank, "sym_a sym_b"), sorted by rank')
    L.append('MERGES = [')
    for rk, m in sel:
        L.append(f'    ({rk}, {json.dumps(m)}),')
    L.append(']')
    L.append('')
    L.append('# (text -> ids) measured with llama.cpp llama-tokenize v1.1.1')
    L.append('# (tokenizer pre=qwen4) against the real model file; --no-bos.')
    L.append('CASES = [')
    for s in CASES:
        L.append(f'    ({json.dumps(s)}, {tok_ids[s]!r}),')
    L.append(']')
    L.append('')
    with open("tests/gfx1151/qwen4_tokenizer_fixture.py", "w") as f:
        f.write("\n".join(L))
    print(f"fixture written: {len(need_tok)} tokens, {len(sel)} merges, "
          f"{len(CASES)} cases")


if __name__ == "__main__":
    sys.exit(main())