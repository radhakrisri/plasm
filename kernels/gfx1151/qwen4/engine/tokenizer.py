#!/usr/bin/env python3
"""M3: Qwen4 GGUF tokenizer (stdlib only), matching llama.cpp pre=qwen4.

The GGUF metadata says: tokenizer.ggml.model=gpt2, pre=qwen4,
clean_spaces=false, add_bos=false, add_eos=false.  In llama.cpp
(v1.1.1, src/llama-vocab.cpp) that means:

  * metaspace escaping: every ' ' becomes U+0120 (Ġ); spaces are kept;
  * QWEN35 pretokenizer regex
    (?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])
    |[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}
   | ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+
    applied leftmost-first with real regex backtracking semantics
    (note Ġ itself is \\p{L}, so escaped words are single letter runs);
  * ignore_merges=true: if the whole pretoken is a vocab entry it is one
    token; otherwise standard BPE over UTF-8 characters using
    tokenizer.ggml.merges ranks — llama's bigram queue merges one
    occurrence at a time, leftmost-lowest-rank first (this differs from
    the classic gpt2 "merge all occurrences" loop on inputs like "aaa");
  * decode: concat token strings, reverse the metaspace (Ġ -> ' ').

Unicode property classes come from unicodedata (no third-party `regex`).
"""
import re
import unicodedata

METASPACE = "\u0120"  # Ġ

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
    """Split metaspace-escaped text into pretokens, faithfully following
    the QWEN35 regex alternative order and backtracking semantics."""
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
            words.append(text[i:j])
            i = j
            break
        else:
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


class Qwen4Tokenizer:
    def __init__(self, tokens, merges):
        """tokens: list indexed by token id (None = unused slot);
        merges: merge entries "sym_a sym_b" in rank order."""
        self.tokens = list(tokens)
        self.tok2id = {}
        for i, t in enumerate(tokens):
            if t is not None and t not in self.tok2id:
                self.tok2id[t] = i
        self.ranks = {}
        for rank, m in enumerate(merges):
            parts = m.split(" ")
            if len(parts) == 2:
                self.ranks[(parts[0], parts[1])] = rank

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
        escaped = text.replace(" ", METASPACE)
        ids = []
        for word in pretokenize(escaped):
            ids.extend(self._encode_word(word))
        return ids

    def _encode_word(self, word):
        # ignore_merges fast path: whole pretoken in vocab -> single token.
        if word in self.tok2id:
            return [self.tok2id[word]]
        syms = list(word)  # UTF-8 char boundaries == codepoints here
        while len(syms) > 1:
            best_rank, bi = None, -1
            for idx in range(len(syms) - 1):
                r = self.ranks.get((syms[idx], syms[idx + 1]))
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank, bi = r, idx
            if bi < 0:
                break
            syms[bi:bi + 2] = [syms[bi] + syms[bi + 1]]
        out = []
        for s in syms:
            tid = self.tok2id.get(s)
            if tid is None:
                raise ValueError(f"token {s!r} (word {word!r}) not in vocab")
            out.append(tid)
        return out

    def decode(self, ids):
        return "".join(self.tokens[i] for i in ids).replace(METASPACE, " ")