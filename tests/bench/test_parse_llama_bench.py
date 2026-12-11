#!/usr/bin/env python3
"""Unit tests for scripts/bench/parse_llama_bench.py: parse `llama-bench
--output-format csv` output into rows and summarize repetitions. Stdlib only.
"""
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "bench"))

import parse_llama_bench  # noqa: E402

# Header mirrors llama.cpp tools/bench/llama-bench.cpp CSV output (column
# order may drift between releases; the parser must be header-driven).
CSV_HEADER = (
    "llama.cpp,commit,GGUF model name,quantization,backend,ngl,n_threads,"
    "main_gpu,tensor_split,test,opt_level,n_prompts,n_batch,avg_ns,std_ns,"
    "t/s,sdev,t/s@F16,sdev@F16,size (MB),factor,offset_ts,no"
)

CSV_BODY = "\n".join(
    [
        '"8060sgfx","abc1234","Qwen4-35B-A3B-UD-Q4_K_M","Q4_K","ROCm",49,32,0,,"pp512",0,512,512,1234567.0,1234.0,414.93,0.41,414.93,0.41,1234.0,1.0,,1',
        '"8060sgfx","abc1234","Qwen4-35B-A3B-UD-Q4_K_M","Q4_K","ROCm",49,32,0,,"pp512",0,512,512,1200000.0,2222.0,427.31,0.79,427.31,0.79,1234.0,1.0,,2',
        '"8060sgfx","abc1234","Qwen4-35B-A3B-UD-Q4_K_M","Q4_K","ROCm",49,32,0,,"tg128",0,1,128,9800000.0,5000.0,102.04,0.05,102.04,0.05,1234.0,1.0,,3',
    ]
)


class ParseTest(unittest.TestCase):
    def setUp(self):
        self.rows = parse_llama_bench.parse_csv(CSV_HEADER + "\n" + CSV_BODY + "\n")

    def test_row_count_and_fields(self):
        self.assertEqual(len(self.rows), 3)
        r = self.rows[0]
        self.assertEqual(r.test, "pp512")
        self.assertAlmostEqual(r.tps, 414.93)
        self.assertAlmostEqual(r.sdev, 0.41)
        self.assertEqual(r.backend, "ROCm")
        self.assertEqual(r.model, "Qwen4-35B-A3B-UD-Q4_K_M")
        self.assertEqual(r.commit, "abc1234")

    def test_summarize_groups_by_test(self):
        summary = parse_llama_bench.summarize(self.rows)
        self.assertEqual(sorted(summary.keys()), ["pp512", "tg128"])
        pp = summary["pp512"]
        self.assertEqual(pp.n, 2)
        # mean of 414.93 and 427.31
        self.assertAlmostEqual(pp.mean_tps, (414.93 + 427.31) / 2, places=4)
        self.assertAlmostEqual(pp.std_tps, ((0.41**2 + 0.79**2) / 2) ** 0.5, places=3)
        self.assertAlmostEqual(summary["tg128"].mean_tps, 102.04)

    def test_tolerates_extra_columns_and_reordered_header(self):
        header = "test,t/s,backend\n"
        body = '"tg128","55.5","Vulkan"\n"pp512","900.0","Vulkan"\n'
        rows = parse_llama_bench.parse_csv(header + body)
        self.assertEqual([r.test for r in rows], ["tg128", "pp512"])
        self.assertAlmostEqual(rows[0].tps, 55.5)

    def test_skips_comment_and_blank_lines(self):
        text = "# comment\n\n" + CSV_HEADER + "\n" + CSV_BODY + "\n\n# tail\n"
        rows = parse_llama_bench.parse_csv(text)
        self.assertEqual(len(rows), 3)

    def test_missing_required_column_raises(self):
        with self.assertRaises(parse_llama_bench.BenchParseError):
            parse_llama_bench.parse_csv("foo,bar\n1,2\n")

    def test_format_markdown_table(self):
        out = parse_llama_bench.format_markdown(parse_llama_bench.summarize(self.rows))
        self.assertIn("pp512", out)
        self.assertIn("421.12", out)  # mean of the two pp512 rows


if __name__ == "__main__":
    unittest.main()