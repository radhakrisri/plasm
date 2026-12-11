#!/usr/bin/env python3
"""Unit tests for scripts/bench/expert_overlap.py (S6, #28): parse
llama-eval-callback-style `ffn_moe_topk` dumps into per-layer expert-id
sequences and compute E[distinct experts | B] over B consecutive tokens.

All fixtures are synthetic: no GPU, no model, stdlib only.
"""
import json
import random
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "bench"))

import expert_overlap  # noqa: E402
import roofline  # noqa: E402


def line(layer, step, n_tokens, ids, n_expert=8):
    """One JSONL dump line as emitted by scripts/bench/moe_dump/moe_dump.cpp."""
    return json.dumps({
        "step": step,
        "tensor": f"ffn_moe_topk-{layer}",
        "n_expert": n_expert,
        "n_tokens": n_tokens,
        "ids": ids,
    })


# Tensor layout is [n_expert, n_tokens] flattened column-fastest, i.e.
# ids[tok * n_expert + k] is expert k of token tok.
def ids_for(token_sets, n_expert=8):
    out = []
    for s in token_sets:
        assert len(s) == n_expert
        out.extend(s)
    return out


class ParseDumpTest(unittest.TestCase):
    def test_chunks_and_steps_in_order(self):
        # Layer 0: prompt arrives in two ubatch chunks (2 + 3 tokens), then
        # generated tokens 0 and 1. Layer 1: single prompt chunk of 1 token.
        text = "\n".join([
            line(0, -1, 2, ids_for([{1, 2, 3, 4, 5, 6, 7, 8},
                                    {2, 3, 4, 5, 6, 7, 8, 9}])),
            line(0, -1, 3, ids_for([{3, 4, 5, 6, 7, 8, 9, 10},
                                    {4, 5, 6, 7, 8, 9, 10, 11},
                                    {5, 6, 7, 8, 9, 10, 11, 12}])),
            line(0, 0, 1, ids_for([{6, 7, 8, 9, 10, 11, 12, 13}])),
            line(0, 1, 1, ids_for([{7, 8, 9, 10, 11, 12, 13, 14}])),
            line(1, -1, 1, ids_for([{100, 101, 102, 103, 104, 105, 106, 107}])),
        ]) + "\n"
        layers = expert_overlap.parse_dump(text)
        self.assertEqual(set(layers), {"ffn_moe_topk-0", "ffn_moe_topk-1"})
        seq0 = layers["ffn_moe_topk-0"]
        # prompt chunks concatenated in arrival order, then generated tokens
        self.assertEqual(len(seq0), 2 + 3 + 2)
        self.assertEqual(seq0[0], frozenset({1, 2, 3, 4, 5, 6, 7, 8}))
        self.assertEqual(seq0[4], frozenset({5, 6, 7, 8, 9, 10, 11, 12}))
        self.assertEqual(seq0[5], frozenset({6, 7, 8, 9, 10, 11, 12, 13}))
        self.assertEqual(seq0[6], frozenset({7, 8, 9, 10, 11, 12, 13, 14}))
        self.assertEqual(len(layers["ffn_moe_topk-1"]), 1)

    def test_empty_dump_raises(self):
        with self.assertRaises(expert_overlap.OverlapError):
            expert_overlap.parse_dump("")

    def test_bad_ids_raise(self):
        bad = json.dumps({"step": 0, "tensor": "ffn_moe_topk-0",
                          "n_expert": 8, "n_tokens": 1, "ids": [1, 2, 3]})
        with self.assertRaises(expert_overlap.OverlapError):
            expert_overlap.parse_dump(bad + "\n")


class DistinctWindowTest(unittest.TestCase):
    def test_hand_computed(self):
        seq = [
            frozenset({1, 2}),
            frozenset({2, 3}),
            frozenset({3, 4}),
        ]
        self.assertEqual(expert_overlap.window_distinct(seq, 1), [2, 2, 2])
        self.assertEqual(expert_overlap.window_distinct(seq, 2), [3, 3])
        self.assertEqual(expert_overlap.window_distinct(seq, 3), [4])
        self.assertEqual(expert_overlap.window_distinct(seq, 4), [])

    def test_identical_routing_is_flat(self):
        # Every token picks the same K experts: distinct count is K for all B.
        fixed = frozenset(range(8))
        seq = [fixed] * 100
        for b in (1, 2, 4, 8, 16):
            self.assertEqual(expert_overlap.mean_distinct(seq, b), 8.0)


class RandomRoutingTest(unittest.TestCase):
    """Against the analytic independent-routing expectation E(B) =
    N (1 - (1 - K/N)^B) used by roofline.expected_distinct_experts."""

    N, K = 256, 8

    def setUp(self):
        rng = random.Random(42)
        self.seq = [
            frozenset(rng.sample(range(self.N), self.K)) for _ in range(4000)
        ]

    def test_matches_analytic_independent(self):
        for b in (2, 4, 8, 16):
            expected = roofline.expected_distinct_experts(self.N, self.K, b)
            got = expert_overlap.mean_distinct(self.seq, b)
            # Sampling noise on 4000-window tokens is small; 2 % is generous.
            self.assertAlmostEqual(got, expected, delta=0.02 * expected,
                                   msg=f"B={b}: got {got}, expected {expected}")

    def test_monotone_in_b(self):
        prev = 0.0
        for b in (1, 2, 4, 8, 16):
            cur = expert_overlap.mean_distinct(self.seq, b)
            self.assertGreaterEqual(cur, prev)
            prev = cur


class CalibrateTest(unittest.TestCase):
    N, K = 256, 8

    def test_independent_measures_as_one(self):
        e_indep = roofline.expected_distinct_experts(self.N, self.K, 8)
        self.assertAlmostEqual(
            expert_overlap.calibrate_overlap(e_indep, self.N, self.K, 8), 1.0)

    def test_full_overlap_measures_as_zero(self):
        self.assertAlmostEqual(
            expert_overlap.calibrate_overlap(8.0, self.N, self.K, 8), 0.0)

    def test_midpoint(self):
        e_indep = roofline.expected_distinct_experts(self.N, self.K, 8)
        e_meas = 0.5 * (8.0 + e_indep)
        self.assertAlmostEqual(
            expert_overlap.calibrate_overlap(e_meas, self.N, self.K, 8), 0.5)

    def test_clamped(self):
        # Noisy measurements outside [K, E_indep] clamp into [0, 1].
        self.assertAlmostEqual(
            expert_overlap.calibrate_overlap(4.0, self.N, self.K, 8), 0.0)
        e_indep = roofline.expected_distinct_experts(self.N, self.K, 8)
        self.assertAlmostEqual(
            expert_overlap.calibrate_overlap(e_indep + 5, self.N, self.K, 8), 1.0)


if __name__ == "__main__":
    unittest.main()