"""F4-host M3 tokenizer fixture — GENERATED, do not edit by hand.

Source: tokenizer.ggml.{tokens,merges} of
  Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf (Unsloth UD-Q4_K_M).
Regenerate on strix-2 with
  kernels/gfx1151/qwen4/engine/gen_tokenizer_fixture.py
(see experiments/f4h.md E4).

MERGES holds only the merge entries that can compete during BPE of
CASES below (all adjacent pairs arising along the true merge path);
relative rank order is preserved, so BPE over this subset follows the
identical trajectory as the full 247,587-entry table for these words.
"""

# token id -> token string (real GGUF vocab ids)
TOKENS = {
    17: "2",
    19: "4",
    220: "\u0120",
    256: "\u0120\u0120",
    279: "\u0120the",
    760: "The",
    1214: "\u0120ind",
    1414: "\u0120text",
    1743: "Un",
    1814: "\u0120world",
    7338: "\u0120sat",
    7993: "\u0120cat",
    14556: "hello",
    15397: "ented",
    23017: "vable",
    30754: "belie",
}

# merge entries in rank order (subset of tokenizer.ggml.merges)
MERGES = [
    "\u0120 \u0120",
    "i n",
    "\u0120 t",
    "\u0120\u0120 \u0120",
    "a t",
    "e n",
    "o r",
    "\u0120t h",
    "\u0120 c",
    "l e",
    "\u0120 s",
    "\u0120th e",
    "\u0120 w",
    "e d",
    "e l",
    "n d",
    "en t",
    "e x",
    "t h",
    "a b",
    "h e",
    "l o",
    "n t",
    "ex t",
    "d e",
    "ab le",
    "in d",
    "l d",
    "\u0120 i",
    "el l",
    "i e",
    "l l",
    "t e",
    "l i",
    "T he",
    "b le",
    "c a",
    "T h",
    "\u0120t e",
    "w o",
    "b e",
    "or ld",
    "\u0120t ext",
    "U n",
    "\u0120w orld",
    "b l",
    "x t",
    "r l",
    "\u0120w or",
    "c at",
    "el lo",
    "e v",
    "d en",
    "t ed",
    "v a",
    "\u0120s at",
    "\u0120c at",
    "s a",
    "b el",
    "el i",
    "h ello",
    "ent ed",
    "n b",
    "\u0120t ex",
    "v able",
    "bel ie",
    "ind ent",
    "s at",
    "ie v",
    "h el",
    "w or",
    "d ent",
]

# (text -> ids) measured with llama.cpp llama-tokenize v1.1.1
# (tokenizer pre=qwen4) against the real model file; --no-bos.
CASES = [
    (" the", [279]),
    ("hello world", [14556, 1814]),
    ("Unbelievable", [1743, 30754, 23017]),
    ("42", [19, 17]),
    ("  indented   text", [220, 1214, 15397, 256, 1414]),
    ("The cat sat", [760, 7993, 7338]),
]
