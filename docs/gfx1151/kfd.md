# gfx1151 production `/dev/kfd` layer (`kernels/gfx1151/`)

Task **F2** ([issue #8](https://github.com/radhakrisri/plasm/issues/8)) promotes the S2
bring-up prototype (`kernels/gfx1151/proto/`) to a production layer and removes the
last gfx1151-specific constants from it. Everything a queue needs is read from the
host's KFD topology at run time.

```
kernels/gfx1151/
  kfd.asm          zero-libc KFD layer: init, alloc, enqueue, kick, sync, dispatch, fini
  kfd_consts.inc   ioctl numbers, PM4 packet headers, SH register IDs, gfx11 GCR value
  kfd_smoke.asm    smoke harness: single / multi / long dispatch modes, verifies output
  k_smoke.asm      the dispatch target kernel (out[tid] = tid*3 + base), assembled by rdna.py
  Makefile         all | verify | run | run-multi | run-long
scripts/kfd/
  kfd_topology.py  reference implementation of the sizing rules + host tool
tests/kfd/
  test_kfd_topology.py  unit tests for the rules above (stdlib only, no GPU)
  test_pm4_consts.py    source-text invariants: no gfx1201 GCR, no hard-coded sizes
  run_smoke.sh      run a smoke binary on a Strix host under the GPU lock
```

## Runtime parameters (nothing is hard-coded)

`kfd_init` scans `/sys/class/kfd/kfd/topology/nodes/<N>/{gpu_id,properties}`,
picks a node **by capability** and derives every size from that node:

| value | rule | why |
| --- | --- | --- |
| node | `gpu_id != 0` and `drm_render_minor != 0`; prefer `gfx_target_version == GFX_TARGET_GFX1151`, else the first GPU node | a CPU node of an APU reports zeros; selection by index would break on the next APU |
| render node | `/dev/dri/renderD<drm_render_minor>` | the minor is not stable across boots |
| `cu_count` | `simd_count / simd_per_cu` | 80/2 = 40 on strix |
| `wave_num` | `cu_count * simd_per_cu * max_waves_per_simd` | 1280 on strix |
| `debug_memory_size` | `ALIGN(wave_num * 32, 64)` | **not exposed in sysfs**; derived, 40960 on strix |
| `cwsr_size` | sysfs `cwsr_size` | 19185664 on strix |
| `ctl_stack_size` | sysfs `ctl_stack_size` | 16384 on strix |
| `num_xcc` | sysfs `num_xcc`, **default 1** when absent | older kernels do not publish it |
| CWSR mapping | `ALIGN(cwsr_size + debug_memory_size, 4096) * num_xcc` | 19226624 on strix |

`AMDKFD_IOC_CREATE_QUEUE` (`drivers/gpu/drm/amd/amdkfd/kfd_queue.c`,
`kfd_queue_acquire_buffers`) rejects a `ctl_stack_size` that is not *exactly* the
topology value and a CWSR mapping that is not *exactly*
`ALIGN(cwsr_size + debug_memory_size, PAGE) * num_xcc`, so hard-coded gfx1151
constants would fail with an opaque `EINVAL` on any other APU. Missing or zero
required properties are fatal with a new stage code `-13` rather than being guessed.

`scripts/kfd/kfd_topology.py` is the unit-tested reference implementation of the same
rules, and doubles as a host tool:

```console
$ python3 scripts/kfd/kfd_topology.py            # derived sizes for this host
node=node1
cu_count=40
wave_count=1280
cwsr_alloc_size=19226624
ctl_stack_size=16384
...
$ python3 scripts/kfd/kfd_topology.py --shell    # export PLASM_KFD_* for a shell
$ python3 scripts/kfd/kfd_topology.py --sysfs <dir> --target 110501
```

The smoke prints what it derived, which is the evidence that nothing is baked in:

```
KFD-GFX1151 topo: node=1 gfx=110501 cu=40 waves=1280 cwsr=19185664 dbg=40960 alloc=19226624 ctl=16384 xcc=1
```

### Environment overrides

| variable | effect |
| --- | --- |
| `PLASM_KFD_GFX_TARGET` | required `gfx_target_version` (default `110501`); a new APU runs without a rebuild |
| `PLASM_KFD_NODE` | force a topology node index (debugging) |
| `PLASM_RENDER_NODE` | force the render node path (debugging) |

## gfx11 acquire (was gfx1201)

The prototype inherited RDNA4's acquire pair (`PM4_GCR_BAR_GFX12` /
`PM4_GCR_SYS_GFX12`). gfx11 uses a single value, per
`gfx_v11_0.c:gfx_v11_0_emit_mem_sync()`:

```
PM4_GCR_ACQ_GFX11 = 0xC3B1
  = GLI_INV | GLM_WB | GLM_INV | GLK_INV | GLV_INV | GL1_INV | GL2_INV | GL2_WB
```

BAR-acquire and SYS-acquire differ only by the preceding `CS_PARTIAL_FLUSH`, so one
constant serves both. This matters as soon as a queue runs more than one dispatch:
the second acquire in a queue used to hand the GPU an invalid cache-control word.

## Multiple dispatches and the auto-kick

`kfd_enqueue` publishes work itself once a batch grows: it kicks the doorbell on
dispatch **#16** and then every **64** dispatches (`test eax,63`), so a caller that
only calls `kfd_dispatch` still makes progress. `kfd_sync` always kicks before
waiting. `kfd_kicks()` returns the doorbell-write count since init, which the smoke
asserts on so a regression in the auto-kick path fails loudly instead of hanging.

## Running it

Everything that touches `/dev/kfd` must take the GPU lock on the shared Strix hosts.

```console
# build (needs nasm + llvm-objdump for k_smoke.bin)
make -C kernels/gfx1151 all

# offline verify: disassemble k_smoke.bin for gfx1151 + ELF header checks
make -C kernels/gfx1151 verify

# on a GPU host, under the lock
flock /srv/plasm/gpu.lock make -C kernels/gfx1151 run          # single
flock /srv/plasm/gpu.lock make -C kernels/gfx1151 run-multi    # 8 dispatches
flock /srv/plasm/gpu.lock make -C kernels/gfx1151 run-long     # 256 dispatches

# or drive it from this repo
tests/kfd/run_smoke.sh -h strix-2 kernels/gfx1151/build/kfd_smoke
```

### Smoke modes

| mode | dispatches | acquire | what it proves |
| --- | --- | --- | --- |
| `single` | 1 | SYS | init, allocation, one dispatch, one verify |
| `multi` | 8 (default) | SYS then **BAR** | a queue survives a second dispatch with the gfx11 GCR value |
| `long` | 256 (≥ 200) | NOBAR between dispatches | the every-64 auto-kick is the only publisher; every output dword of every dispatch is checked |

Each dispatch writes `out[tid] = tid * 3 + base` for 256 threads (`base =
0x1000 + 0x100 * dispatch`) into a 1 KiB per-dispatch output buffer; the host reads
every dword back and compares. Exit codes: `0` pass, `1` init, `2` alloc, `3` sync
timeout, `4` usage, `5` output mismatch, `6` kick-count assertion.

Evidence on strix-1 (kernel 7.0.0-48-generic, `/dev/kfd` 511,0):

```
*** KFD-GFX1151 SMOKE PASS (single): disps=1 dwords=256/256 verified kicks=1 ***
*** KFD-GFX1151 SMOKE PASS (multi): disps=8 dwords=2048/2048 verified kicks=1 ***
*** KFD-GFX1151 SMOKE PASS (long): disps=256 dwords=65536/65536 verified kicks=6 ***
```

(`kicks=6` for 256 dispatches = 1 sync kick + auto-kicks at #16, #64, #128, #192,
#256.)

## CI

The `gpu` job in `.github/workflows/ci.yml` (self-hosted `strix-2`, `--device /dev/kfd`)
runs, in order: the topology parser (no GPU), `make -C kernels/gfx1151 verify`, then
all three smoke modes under `flock /srv/plasm/gpu.lock`. The `offline` job runs
`python3 -m unittest discover tests`, which covers the topology rules and the
source-text invariants without any GPU.

## TODO

- **F1 (PR #27)**: `k_smoke.asm` still uses llvm-mc literals; swap them for the
  `rdna35_gfx11.inc` macros once F1 lands (marked `TODO(F1)` in the file).