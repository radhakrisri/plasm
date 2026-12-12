"""F6a: DFlash2 CPU drafter tests on Strix Halo (Zen 5).

These tests run the real C CPU drafter on the host, so they only execute when
explicitly opted in with PLASM_DF_CPU_TEST=1 (CI skips them; they live outside
tests/gfx1151 on purpose — no_skip_gate does not apply here).
"""