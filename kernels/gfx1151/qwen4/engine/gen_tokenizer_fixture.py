#!/usr/bin/env python3
"""Generate tests/gfx1151/qwen4_tokenizer_fixture.py from the real GGUF.

Run on strix-2 from the repo root copy. Requires ./llama-tokenize (built
from /opt/llama.cpp inside localhost/eval-qwen-llama:latest) next to the
script. Emits a fixture with:
  * TOKENS: final token ids -> strings (real GGUF vocab ids)
  * MERGES: only merge entries that can compete during BPE of CASES
    (all adjacent pairs arising along the true merge path), rank order kept
  * CASES: (text -> ids) measured with llama.cpp llama-tokenize --no-bos
"""
import json
import subprocess
import sys

from kernels.gfx1151.qwen4.parity import gguf_tensor

MODEL = ("/srv/plasm/models/qwen4-35b-a3b/"
         "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf")
KRUN = "./llama-tokenize"
CASES = [" the", "hello world", "Unbelievable", "42",
         "  indented   text", "The cat sat"]


def main():
    g = gguf_tensor.GGUFFile(MODEL)
    merges = g.metadata["tokenizer.ggml.merges"]
    toks = g.metadata["tokenizer.ggml.tokens"]
    rank = {tuple(m.split(" ")): i for i, m in enumerate(merges)}

    # Simulate BPE per case; collect every mergeable adjacent pair that
    # arises -> the only entries that can influence the trajectory.
    needed = set()
    for s in CASES:
        syms = list(s.replace(" ", "\u0120"))
        while len(syms) > 1:
            for a, b in zip(syms, syms[1:]):
                if (a, b) in rank:
                    needed.add((a, b))
            best, bi = None, -1
            for i, (a, b) in enumerate(zip(syms, syms[1:])):
                r = rank.get((a, b))
                if r is not None and (best is None or r < best):
                    best, bi = r, i
            if bi < 0:
                break
            syms[bi:bi + 2] = [syms[bi] + syms[bi + 1]]
    sel = [m for m in merges if tuple(m.split(" ")) in needed]

    # Measure ground-truth ids with llama.cpp.
    tok_ids = {}
    for s in CASES:
        out = subprocess.run(
            [KRUN, "-m", MODEL, "-p", s, "--ids", "--no-bos"],
            capture_output=True, text=True, check=True)
        ids = json.loads(out.stdout.strip().splitlines()[-1])
        strs = [toks[i] for i in ids]
        assert "".join(strs).replace("\u0120", " ") == s, (s, strs)
        tok_ids[s] = ids
    need_tok = sorted({i for ids in tok_ids.values() for i in ids})

    L = []
    L.append('"""F4-host M3 tokenizer fixture — GENERATED, do not edit by hand.')
    L.append('')
    L.append('Source: tokenizer.ggml.{tokens,merges} of')
    L.append('  Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf (Unsloth UD-Q4_K_M).')
    L.append('Regenerate on strix-2 with')
    L.append('  kernels/gfx1151/qwen4/engine/gen_tokenizer_fixture.py')
    L.append('(see experiments/f4h.md E4).')
    L.append('')
    L.append('MERGES holds only the merge entries that can compete during BPE of')
    L.append('CASES below (all adjacent pairs arising along the true merge path);')
    L.append('relative rank order is preserved, so BPE over this subset follows the')
    L.append('identical trajectory as the full 247,587-entry table for these words.')
    L.append('"""')
    L.append('')
    L.append('# token id -> token string (real GGUF vocab ids)')
    L.append('TOKENS = {')
    for i in need_tok:
        L.append(f'    {i}: {json.dumps(toks[i])},')
    L.append('}')
    L.append('')
    L.append('# merge entries in rank order (subset of tokenizer.ggml.merges)')
    L.append('MERGES = [')
    for m in sel:
        L.append(f'    {json.dumps(m)},')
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