# kernels/gfx1151/qwen4 - native gfx1151 (Strix Halo) Qwen4 kernel family.
#
# Builds:
#   build/k_run          generic container runner for the parity/bench harness
#   build/k_<name>.bin   hand-assembled RDNA 3.5 kernels (desc prefix + code)
#   build/k_touch.bin    F4-host M4 stub "touch" kernel (dispatch-graph node)
#   build/stub_runner    zero-libc host runner: executes the one-decode-step
#                        dispatch graph (engine/graph.py --bin) against k_touch
#
# Kernel binaries are verified with toolchain/rdna.py (--arch gfx1151) in
# `make verify`.  The runner links against ../kfd.o (the F2 KFD layer).
#
# GPU runs go through the Python harness (parity tests) and must be wrapped
# in `flock /srv/plasm/gpu.lock` on shared Strix hosts.

BUILD := build
REPO  := ../../..
TOOLCHAIN := $(REPO)/toolchain
KERN_SRC := $(wildcard kernels/*.asm)
KERN_BIN := $(patsubst kernels/%.asm,$(BUILD)/%.bin,$(KERN_SRC))

.PHONY: all verify kernels stub clean

all: $(BUILD)/k_run

stub: $(BUILD)/k_touch.bin $(BUILD)/stub_runner

kernels: $(KERN_BIN)

$(BUILD):
	mkdir -p $@

$(BUILD)/k_run: k_run.asm ../build/kfd.o | $(BUILD)
	nasm -Wall -Werror -w-reloc-rel -w-reloc-abs -f elf64 $< -o $(BUILD)/k_run.o
	ld -static -nostdlib -z noexecstack -o $@ $(BUILD)/k_run.o ../build/kfd.o

../build/kfd.o: ../kfd.asm ../kfd_consts.inc
	$(MAKE) -C .. build/kfd.o

# F4-host M4 stub kernel + dispatch-graph runner (issue #10).
$(BUILD)/k_touch.bin: k_touch.asm $(TOOLCHAIN)/rdna35_gfx11.inc | $(BUILD)
	nasm -Wall -Werror -f bin $< -o $@

$(BUILD)/stub_runner: stub_runner.c ../build/kfd.o | $(BUILD)
	gcc -nostdlib -static -ffreestanding -fno-builtin -fno-stack-protector \
	    -Wall -Werror -o $@ stub_runner.c ../build/kfd.o

# Kernel blobs: desc+code, assembled flat (the RDNA_KERNEL_DESC prefix lives
# inside each kernel .asm via the toolchain include).
$(BUILD)/%.bin: kernels/%.asm $(TOOLCHAIN)/rdna35_gfx11.inc $(TOOLCHAIN)/rdna4_gfx12.inc | $(BUILD)
	nasm -Wall -Werror -I kernels -I ../.. -f bin $< -o $@

# Static checks that need no GPU.
verify: $(BUILD)/k_run $(KERN_BIN) $(BUILD)/k_touch.bin $(BUILD)/stub_runner
	@if [ -n "$(KERN_BIN)" ]; then \
		for b in $(KERN_BIN); do \
			python3 $(TOOLCHAIN)/rdna.py --arch gfx1151 --skip-desc 256 $$b || exit 1; \
		done; \
	else \
		echo "no kernel blobs yet"; \
	fi
	python3 $(TOOLCHAIN)/rdna.py --arch gfx1151 --skip-desc 256 $(BUILD)/k_touch.bin
	! readelf -lW $(BUILD)/k_run | grep -q INTERP
	readelf -lW $(BUILD)/k_run | grep GNU_STACK
	! readelf -lW $(BUILD)/stub_runner | grep -q INTERP
	readelf -lW $(BUILD)/stub_runner | grep GNU_STACK

clean:
	rm -rf $(BUILD)
