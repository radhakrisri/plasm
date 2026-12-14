#!/usr/bin/env python3
"""Golden-dump set for the DFlash2 reference verifier (numpy-free by design).

Neither the dev workstation nor the strix hosts have numpy, so the dump-set
logic lives here in pure stdlib and is unit-tested in
tests/dflash2/test_refdump.py. verify_dflash2_ref.py calls plan_dump_set() +
write_dumps() so --dump-dir emits the full set bench_dflash2_cpu needs
(taps/emb inputs, BF16 refs unconditionally, Q8_0/Q4_0 refs when computed).
"""
import os

INPUT_FILES = ("taps_ctx.f32", "emb_block.f32")
BF16_FILES = ("ref_xf_bf16.f32", "ref_hp_bf16.f32")
Q8_FILES = ("ref_xf_q8.f32", "ref_hp_q8.f32")
Q4_FILES = ("ref_xf_q4.f32", "ref_hp_q4.f32")


def plan_dump_set(has_q8=False, has_q4=False):
    """File names --dump-dir must write. BF16 refs are unconditional: the CPU
    drafter parity gate compares against them regardless of what got packed."""
    names = list(INPUT_FILES) + list(BF16_FILES)
    if has_q8:
        names += list(Q8_FILES)
    if has_q4:
        names += list(Q4_FILES)
    return names


def write_dumps(dump_dir, arrays):
    """Write {filename: array-like-with-tofile} into dump_dir; return names written."""
    os.makedirs(dump_dir, exist_ok=True)
    for name in sorted(arrays):
        arrays[name].tofile(os.path.join(dump_dir, name))
    return sorted(arrays)