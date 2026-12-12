#!/usr/bin/env python3
"""M3: Qwen4 GGUF tokenizer (stdlib only), matching llama.cpp pre=qwen4.

The GGUF metadata says: tokenizer.ggml.model=gpt2, pre=qwen4,
clean_spaces=false, add_bos=false, add_eos=false.  In llama.cpp
(v1.1.1, src/llama-vocab.cpp + src/unicode.cpp) that means:

  * escape_whitespaces=false for ALL BPE models (llama-vocab.cpp:2455),
    and the QWEN35 pre-type does not re-enable it, so the text is split
    raw — spaces are NOT escaped to a metaspace char up front;
  * byte_encode stays TRUE for QWEN35 (no case sets it false), so each
    pretoken is then passed through unicode_byte_encoding_process():
    every UTF-8 byte maps through the byte table — printable bytes
    (0x21-0x7E, 0xA1-0xAC, 0xAE-0xFF) stay themselves, every other byte
    maps to U+0100+n (n = number of unmapped bytes below it).  The whole
    vocab lives in that space: ' ' -> U+0120 (Ġ), '\n' -> U+010A (Ċ),
    '\t' -> U+0109 (ĉ), 'naïve' -> 'naÃ¯ve';
  * QWEN35 pretokenizer regex
    (?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])
    |[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}
   | ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+
    applied leftmost-first with real regex backtracking semantics
    (llama.cpp uses a hand-written splitter for this regex, unicode.cpp
    unicode_regex_split_custom_qwen35);  note Ġ is \\p{L}, so an escaped
    word would be a single letter run — but we split RAW text, so real
    spaces hit the ' ?' alternatives instead;
  * ignore_merges=true: if the whole (byte-encoded) pretoken is a vocab
    entry it is one token; otherwise standard BPE over the codepoints of
    the encoded string using tokenizer.ggml.merges ranks — llama's
    bigram queue merges one occurrence at a time, lowest rank first
    (this differs from the classic gpt2 "merge all occurrences" loop on
    inputs like "aaa");
  * decode: llama_decode_text() — map every codepoint of every token
    string back through the byte table, concatenate the bytes, and UTF-8
    decode the result.

Unicode property classes come from unicodedata (no third-party `regex`).
"""
import heapq
import re
import unicodedata

# Alternative 1 of the QWEN35 regex (contractions); fixed ASCII, so `re`
# is faithful here.
_CONTR_RE = re.compile(r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])")


def _cat(ch):
    return unicodedata.category(ch)


def _is_letter(ch):
    return _cat(ch)[0] == "L"


def _is_mark(ch):
    return _cat(ch)[0] == "M"


def _is_number(ch):
    return _cat(ch)[0] == "N"


def _is_ws(ch):
    return ch.isspace()


def _is_lm(ch):
    c = _cat(ch)
    return c[0] == "L" or c[0] == "M"


def pretokenize(text):
    """Split raw text into pretokens, faithfully following the QWEN35
    regex alternative order and backtracking semantics."""
    words = []
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        # A: contraction
        m = _CONTR_RE.match(text, i)
        if m:
            words.append(m.group())
            i = m.end()
            continue
        # B: [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+  (greedy optional prefix, then
        # backtracks to the no-prefix alternative)
        end = -1
        if not _is_letter(ch) and not _is_number(ch) and ch not in "\r\n":
            # with-prefix path
            if i + 1 < n and _is_lm(text[i + 1]):
                j = i + 1
                while j < n and _is_lm(text[j]):
                    j += 1
                end = j
        if end < 0 and _is_lm(ch):
            # no-prefix path
            j = i
            while j < n and _is_lm(text[j]):
                j += 1
            end = j
        if end > i:
            words.append(text[i:end])
            i = end
            continue
        # C: \p{N}
        if _is_number(ch):
            words.append(ch)
            i += 1
            continue
        # D: ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*  (greedy optional single space,
        # backtracks to no-space)
        d_end = -1
        for start in (i + 1, i):
            if start > i and text[i] != " ":
                continue
            if start >= n or _is_ws(text[start]) or _is_lm(text[start]) \
                    or _is_number(text[start]):
                continue
            j = start
            while j < n and not _is_ws(text[j]) and not _is_lm(text[j]) \
                    and not _is_number(text[j]):
                j += 1
            if j == start:
                continue
            while j < n and text[j] in "\r\n":
                j += 1
            d_end = j
            break
        if d_end > 0:
            words.append(text[i:d_end])
            i = d_end
            continue
        # E: \s*[\r\n]+   (greedy \s*, then [\r\n]+ from the LAST newline
        # of the whitespace run)
        e = i
        while e < n and _is_ws(text[e]):
            e += 1
        k = -1
        for p in range(i, e):
            if text[p] in "\r\n":
                k = p
        if k >= 0:
            j = k
            while j < n and text[j] in "\r\n":
                j += 1
            words.append(text[i:j])
            i = j
            continue
        # F: \s+(?!\S) — greedy \s+ backtracks to (run-1) chars when the
        # run is followed by a non-space; matches the full run at EOF.
        if e > i:
            take = e - i
            if e < n and not _is_ws(text[e]):
                take -= 1
            if take > 0:
                words.append(text[i:i + take])
                i += take
                continue
        # unreachable for any input (every char matches some alternative),
        # but never spin:
        words.append(ch)
        i += 1
    return words


# ---- GPT-2 byte encoding (llama.cpp src/unicode.cpp) ---------------------
# unicode_byte_to_utf8_map(): printable byte ranges stay themselves; every
# other byte maps to U+0100+n in ascending byte order.  The vocab is
# entirely inside this space (verified: no token string contains a code
# point above U+0143).

def _build_byte_maps():
    byte_to_cpt = []
    cpt_to_byte = {}
    n = 0
    for ch in range(256):
        if 0x21 <= ch <= 0x7E or 0xA1 <= ch <= 0xAC or 0xAE <= ch <= 0xFF:
            byte_to_cpt.append(ch)
            cpt_to_byte[ch] = ch
        else:
            byte_to_cpt.append(0x100 + n)
            cpt_to_byte[0x100 + n] = ch
            n += 1
    return byte_to_cpt, cpt_to_byte


BYTE_TO_CPT, CPT_TO_BYTE = _build_byte_maps()


def byte_encode(word):
    """llama.cpp unicode_byte_encoding_process(): map every UTF-8 byte of
    word through the byte table (applied per pretoken, after splitting).
    """
    return "".join(chr(BYTE_TO_CPT[b]) for b in word.encode("utf-8"))


def byte_decode(text):
    """llama.cpp llama_decode_text(): map every codepoint back to its byte
    and UTF-8 decode.  Codepoints outside the byte table would decode to a
    "[UNK_BYTE_0x..]" marker in llama.cpp; this vocab never produces them.
    """
    buf = bytearray()
    for ch in text:
        b = CPT_TO_BYTE.get(ord(ch))
        if b is None:
            raise ValueError(f"codepoint U+{ord(ch):04X} is not a byte token")
        buf.append(b)
    return buf.decode("utf-8")


def bpe_word(word, ranks):
    """Faithful port of the llama.cpp llm_tokenizer_bpe_session::tokenize()
    inner loop (src/llama-vocab.cpp, v1.1.1).

    Symbols are UTF-8 chars linked in a prev/next chain; a min-heap of
    bigrams keyed by (rank, left index) pops ONE occurrence at a time
    (C++ comparator: rank asc, then left asc); stale entries are skipped
    when the merged span no longer matches.  This is NOT the classic
    "merge all lowest-rank occurrences" loop.

    word must already be byte-encoded (see byte_encode); ranks maps
    (left, right) symbol pairs to their full-table rank.  Returns
    (symbols, fired): the surviving token strings in order, and the list
    of (rank, left_text, right_text, adjacencies) in merge order, where
    adjacencies lists every (a, b) pair of adjacent surviving symbols at
    the moment of the merge.
    """
    syms = [[c, 1, i - 1, i + 1 if i + 1 < len(word) else -1]
            for i, c in enumerate(word)]  # [text, n, prev, next]
    queue = []
    fired = []

    def add_new_bigram(left, right):
        if left == -1 or right == -1:
            return
        rank = ranks.get((syms[left][0], syms[right][0]))
        if rank is None:
            return
        heapq.heappush(queue, (rank, left,
                               syms[left][1] + syms[right][1], right))

    for i in range(1, len(syms)):
        add_new_bigram(i - 1, i)

    while queue:
        rank, left, size, right = heapq.heappop(queue)
        ls, rs = syms[left], syms[right]
        if ls[1] == 0 or rs[1] == 0 or ls[1] + rs[1] != size:
            continue  # stale bigram
        adj = []
        prev = ls[2]
        cur = left
        while cur != -1:
            nxt = syms[cur][3]
            if prev != -1:
                adj.append((syms[prev][0], syms[cur][0]))
            prev, cur = cur, nxt
        fired.append((rank, ls[0], rs[0], adj))
        # merge the right sym into the left one: in C++ the symbol is a
        # span into the word (text pointer + length) and the merge just
        # grows the left span (left_symbol.n += right_symbol.n), so the
        # left symbol's current text becomes the concatenation; mirror
        # that explicitly here.
        ls[0] += rs[0]
        ls[1] += rs[1]
        rs[1] = 0
        ls[3] = rs[3]
        if rs[3] >= 0:
            syms[rs[3]][2] = left
        add_new_bigram(ls[2], left)   # left side of current symbol
        add_new_bigram(left, ls[3])   # right side of current symbol

    return [s[0] for s in syms if s[1] > 0], fired


class Qwen4Tokenizer:
    def __init__(self, tokens, merges):
        """tokens: list indexed by token id (None = unused slot);
        merges: merge entries, either "sym_a sym_b" strings (rank = list
        index; first occurrence of a pair wins — llama.cpp load_bpe_ranks
        uses emplace, which does not overwrite) or (rank, "sym_a sym_b")
        tuples carrying the real full-table rank."""
        self.tokens = list(tokens)
        self.tok2id = {}
        for i, t in enumerate(tokens):
            if t is not None and t not in self.tok2id:
                self.tok2id[t] = i
        self.ranks = {}
        for rank, m in enumerate(merges):
            if isinstance(m, tuple):
                rank, m = m
            parts = m.split(" ")
            if len(parts) == 2:
                self.ranks.setdefault((parts[0], parts[1]), rank)

    @classmethod
    def from_gguf(cls, gguf):
        """Build from a parsed GGUFFile (parity/gguf_tensor.py)."""
        md = gguf.metadata
        model = md.get("tokenizer.ggml.model")
        pre = md.get("tokenizer.ggml.pre")
        if model != "gpt2":
            raise NotImplementedError(f"tokenizer.ggml.model={model!r}")
        if pre != "qwen4":
            raise NotImplementedError(f"tokenizer.ggml.pre={pre!r}")
        if md.get("tokenizer.ggml.clean_spaces", True):
            raise NotImplementedError("clean_spaces=true not supported")
        return cls(md["tokenizer.ggml.tokens"], md["tokenizer.ggml.merges"])

    def encode(self, text):
        # split RAW text (escape_whitespaces=false for BPE models), then
        # byte-encode each pretoken (byte_encode=true for QWEN35).
        ids = []
        for word in pretokenize(text):
            ids.extend(self._encode_word(byte_encode(word)))
        return ids

    def _encode_word(self, word):
        # word is already byte-encoded.  ignore_merges fast path: whole
        # pretoken in vocab -> single token.
        if word in self.tok2id:
            return [self.tok2id[word]]
        syms, _ = bpe_word(word, self.ranks)
        out = []
        for s in syms:
            tid = self.tok2id.get(s)
            if tid is None:
                raise ValueError(f"token {s!r} (word {word!r}) not in vocab")
            out.append(tid)
        return out

    def decode(self, ids):
        return byte_decode("".join(self.tokens[i] for i in ids))