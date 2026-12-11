#!/usr/bin/env python3
"""Parse `llama-bench --output-format csv` output and summarize repetitions.

Header-driven: column order/naming drifts between llama.cpp releases, so we
locate the header line (first non-comment line containing a `t/s` column)
and map columns by name. Stdlib only.
"""
import csv
import io
import math
from dataclasses import dataclass, field
from typing import Dict, List


class BenchParseError(Exception):
    pass


@dataclass
class BenchResult:
    test: str
    tps: float
    sdev: float = 0.0
    backend: str = ""
    model: str = ""
    commit: str = ""
    quant: str = ""
    ngl: str = ""
    n_threads: str = ""
    n_batch: str = ""
    avg_ns: float = 0.0


@dataclass
class Summary:
    test: str
    n: int
    mean_tps: float
    std_tps: float  # pooled from per-run sdev: sqrt(mean(sdev^2))
    rows: List[BenchResult] = field(default_factory=list)
    backend: str = ""
    model: str = ""

    @property
    def min_tps(self) -> float:
        return min(r.tps for r in self.rows)

    @property
    def max_tps(self) -> float:
        return max(r.tps for r in self.rows)


def _find_header(lines):
    for i, line in enumerate(lines):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        cols = next(csv.reader([line]))
        if any(c.strip().rstrip(" ") == "t/s" for c in cols):
            return i, [c.strip() for c in cols]
    raise BenchParseError("no llama-bench CSV header with a 't/s' column found")


def parse_csv(text: str) -> List[BenchResult]:
    lines = [
        ln for ln in text.splitlines()
        if ln.strip() and not ln.lstrip().startswith("#")
    ]
    if not lines:
        raise BenchParseError("empty llama-bench output")
    hdr_i, cols = _find_header(lines)
    idx = {name: i for i, name in enumerate(cols)}
    for required in ("test", "t/s"):
        if required not in idx:
            raise BenchParseError(f"missing required column {required!r}")

    def col(row, name):
        i = idx.get(name)
        return row[i].strip().strip('"') if i is not None and i < len(row) else ""

    results = []
    for row in csv.reader(lines[hdr_i + 1:]):
        if not row:
            continue
        try:
            tps = float(col(row, "t/s"))
        except ValueError:
            continue  # footer/units lines
        sdev_raw = col(row, "sdev")
        avg_raw = col(row, "avg_ns")
        results.append(
            BenchResult(
                test=col(row, "test"),
                tps=tps,
                sdev=float(sdev_raw) if sdev_raw else 0.0,
                backend=col(row, "backend"),
                model=col(row, "GGUF model name") or col(row, "model"),
                commit=col(row, "commit"),
                quant=col(row, "quantization"),
                ngl=col(row, "ngl"),
                n_threads=col(row, "n_threads"),
                n_batch=col(row, "n_batch"),
                avg_ns=float(avg_raw) if avg_raw else 0.0,
            )
        )
    if not results:
        raise BenchParseError("no data rows in llama-bench output")
    return results


def summarize(rows: List[BenchResult]) -> Dict[str, Summary]:
    by_test: Dict[str, List[BenchResult]] = {}
    for r in rows:
        by_test.setdefault(r.test, []).append(r)
    out = {}
    for test, rs in by_test.items():
        mean = sum(r.tps for r in rs) / len(rs)
        pooled = math.sqrt(sum(r.sdev**2 for r in rs) / len(rs)) if rs else 0.0
        out[test] = Summary(
            test=test,
            n=len(rs),
            mean_tps=mean,
            std_tps=pooled,
            rows=rs,
            backend=rs[0].backend,
            model=rs[0].model,
        )
    return out


def format_markdown(summary: Dict[str, Summary]) -> str:
    lines = ["| test | reps | mean t/s | pooled sdev | min | max | backend |",
             "|---|---|---|---|---|---|---|"]
    for test in sorted(summary):
        s = summary[test]
        lines.append(
            f"| {s.test} | {s.n} | {s.mean_tps:.2f} | {s.std_tps:.2f} "
            f"| {s.min_tps:.2f} | {s.max_tps:.2f} | {s.backend} |"
        )
    return "\n".join(lines)


def main(argv=None):
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("files", nargs="+", help="llama-bench CSV outputs ('-' = stdin)")
    ap.add_argument("--markdown", action="store_true")
    args = ap.parse_args(argv)

    all_rows = []
    for path in args.files:
        text = sys.stdin.read() if path == "-" else open(path).read()
        all_rows.extend(parse_csv(text))
    summary = summarize(all_rows)
    if args.markdown:
        print(format_markdown(summary))
    else:
        for test in sorted(summary):
            s = summary[test]
            print(f"{s.test}: n={s.n} mean={s.mean_tps:.2f} t/s "
                  f"pooled_sdev={s.std_tps:.2f} ({s.backend})")
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())