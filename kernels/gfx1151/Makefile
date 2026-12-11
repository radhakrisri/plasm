# kernels/gfx1151 - production gfx1151 /dev/kfd layer (zero-libc, zero-ROCm).
#
# Queue sizes are read from the KFD topology at run time; see
# scripts/kfd/kfd_topology.py (reference implementation) and docs/gfx1151/kfd.md.

BUILD := build
REPO  := ../..
TOOLCHAIN := $(REPO)/toolchain

.PHONY: all verify run run-multi run-long clean

all: $(BUILD)/kfd_smoke

$(BUILD):
	mkdir -p $@

$(BUILD)/k_smoke.bin: k_smoke.asm $(TOOLCHAIN)/rdna4_gfx12.inc | $(BUILD)
	nasm -Wall -Werror -f bin $< -o $@

$(BUILD)/kfd.o: kfd.asm kfd_consts.inc | $(BUILD)
	nasm -Wall -Werror -w-reloc-rel -w-reloc-abs -f elf64 $< -o $@

$(BUILD)/kfd_smoke.o: kfd_smoke.asm kfd_consts.inc $(BUILD)/k_smoke.bin | $(BUILD)
	nasm -Wall -Werror -w-reloc-rel -w-reloc-abs -f elf64 $< -o $@

$(BUILD)/kfd_smoke: $(BUILD)/kfd_smoke.o $(BUILD)/kfd.o
	ld -static -nostdlib -z noexecstack -o $@ $^

# Static checks that need no GPU.
verify: $(BUILD)/k_smoke.bin $(BUILD)/kfd_smoke
	python3 $(TOOLCHAIN)/rdna.py --arch gfx1151 --skip-desc 256 $(BUILD)/k_smoke.bin
	! readelf -lW $(BUILD)/kfd_smoke | grep -q INTERP
	readelf -lW $(BUILD)/kfd_smoke | grep GNU_STACK

# GPU runs (need /dev/kfd; on shared hosts use
# `flock /srv/plasm/gpu.lock make run*`).
run: $(BUILD)/kfd_smoke
	./$(BUILD)/kfd_smoke single

run-multi: $(BUILD)/kfd_smoke
	./$(BUILD)/kfd_smoke multi

run-long: $(BUILD)/kfd_smoke
	./$(BUILD)/kfd_smoke long

clean:
	rm -rf $(BUILD)