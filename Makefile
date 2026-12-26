UNAME_S := $(shell uname -s)
CC ?= clang
AR ?= ar
R6_CFLAGS := -O3 -std=c11 -Wall -Wextra -Werror -ffp-contract=off
R6_DIR := build/r6
R6_SRCS := src/r6_kernels/c95_good_thomas_dft.c src/r6_kernels/c95_entropy_stratification.c
D1_DIR := build/drsp1
D1_SCENE := out/drsp1-gate
LEAN ?= lean
LEAN_DIR := build/lean
LEAN_FLAGS := -R . -DwarningAsError=true

.PHONY: all r6-kernels drsp1-kernel metal wgpu energy lean gates drsp1-gates clean

all: r6-kernels drsp1-kernel
ifeq ($(UNAME_S),Darwin)
	$(MAKE) metal
	@if command -v cargo >/dev/null 2>&1; then $(MAKE) wgpu; fi
	$(MAKE) energy
else
	@if command -v cargo >/dev/null 2>&1; then $(MAKE) wgpu; else echo "[denserender] cargo not found: skipping engines/wgpu (install Rust to build it); C kernels built."; fi
endif

r6-kernels: $(R6_DIR)/libr6_kernels.a $(R6_DIR)/c95_good_thomas_dft $(R6_DIR)/c95_entropy_stratification

$(R6_DIR):
	mkdir -p $(R6_DIR)

$(R6_DIR)/c95_good_thomas_dft.o: src/r6_kernels/c95_good_thomas_dft.c src/r6_kernels/r6_kernels.h | $(R6_DIR)
	$(CC) $(R6_CFLAGS) -DDENSERENDER_R6_LIBRARY -c $< -o $@

$(R6_DIR)/c95_entropy_stratification.o: src/r6_kernels/c95_entropy_stratification.c src/r6_kernels/r6_kernels.h | $(R6_DIR)
	$(CC) $(R6_CFLAGS) -DDENSERENDER_R6_LIBRARY -c $< -o $@

$(R6_DIR)/libr6_kernels.a: $(R6_DIR)/c95_good_thomas_dft.o $(R6_DIR)/c95_entropy_stratification.o
	$(AR) rcs $@ $^

$(R6_DIR)/c95_good_thomas_dft: src/r6_kernels/c95_good_thomas_dft.c src/r6_kernels/r6_kernels.h | $(R6_DIR)
	$(CC) $(R6_CFLAGS) $< -lm -o $@

$(R6_DIR)/c95_entropy_stratification: src/r6_kernels/c95_entropy_stratification.c src/r6_kernels/r6_kernels.h | $(R6_DIR)
	$(CC) $(R6_CFLAGS) $< -lm -o $@

drsp1-kernel: $(D1_DIR)/libdrsp1.a $(D1_DIR)/drsp1_core

$(D1_DIR):
	mkdir -p $(D1_DIR)

$(D1_DIR)/drsp1_core.o: src/drsp1/drsp1_core.c src/drsp1/drsp1.h | $(D1_DIR)
	$(CC) $(R6_CFLAGS) -DDENSERENDER_DRSP1_LIBRARY -c $< -o $@

$(D1_DIR)/libdrsp1.a: $(D1_DIR)/drsp1_core.o
	$(AR) rcs $@ $^

$(D1_DIR)/drsp1_core: src/drsp1/drsp1_core.c src/drsp1/drsp1.h | $(D1_DIR)
	$(CC) $(R6_CFLAGS) $< -o $@

metal: r6-kernels drsp1-kernel
	$(MAKE) -C engines/metal all

wgpu: r6-kernels drsp1-kernel
	cd engines/wgpu && cargo build --release

# lean 4.35.0 kernel check of every specification, with the axioms each theorem depends on
lean:
	mkdir -p $(LEAN_DIR)
	cd proofs/lean && $(LEAN) $(LEAN_FLAGS) -o ../../$(LEAN_DIR)/reverse_uno.olean reverse_uno.lean
	cd proofs/lean && $(LEAN) $(LEAN_FLAGS) -o ../../$(LEAN_DIR)/jolt_spec.olean jolt_spec.lean
	cd proofs/lean && LEAN_PATH=../../$(LEAN_DIR) $(LEAN) $(LEAN_FLAGS) -o ../../$(LEAN_DIR)/cavity_core.olean cavity_core.lean
	cd proofs/lean && LEAN_PATH=../../$(LEAN_DIR) $(LEAN) $(LEAN_FLAGS) -o ../../$(LEAN_DIR)/drsp1_spec.olean drsp1_spec.lean

energy:
ifeq ($(UNAME_S),Darwin)
	clang -O2 tools/energy.c -o tools/energy -framework IOKit -framework CoreFoundation -lIOReport
endif

gates: r6-kernels drsp1-kernel
	./$(R6_DIR)/c95_good_thomas_dft
	./$(R6_DIR)/c95_entropy_stratification
	./$(D1_DIR)/drsp1_core
	./bin/denserender gates
	$(MAKE) drsp1-gates

# reversible gates on a freshly compiled drsp1 pack, on every built backend
drsp1-gates: drsp1-kernel
	./bin/denserender scene build --protocol drsp1 --preset harmonic-knot --primitives 24000 --frames 60 --out $(D1_SCENE)
	./bin/denserender gates --state $(D1_SCENE)
	@if [ -x engines/wgpu/target/release/denserender_wgpu ] && [ -x engines/metal/denserender_metal ]; then ./bin/denserender --backend wgpu gates --state $(D1_SCENE); fi

clean:
	$(MAKE) -C engines/metal clean
	rm -rf $(R6_DIR) $(D1_DIR) $(LEAN_DIR) engines/wgpu/target tools/energy out

.PHONY: laws
laws: laws/drsp1_lattice.c laws/drsp1_lattice.inc
	@set -eu; d=$$(mktemp -d); trap 'rm -rf "$$d"' EXIT; \
	 cc -std=c11 -Wall -Wextra -Werror -ffp-contract=off -O3 -Ilaws laws/drsp1_lattice.c -o "$$d/o3" -lm; \
	 cc -std=c11 -Wall -Wextra -Werror -ffp-contract=off -O0 -Ilaws laws/drsp1_lattice.c -o "$$d/o0" -lm; \
	 cc -std=c11 -Wall -Wextra -Werror -ffp-contract=off -O2 -DGLEAN_TRUE -Ilaws laws/drsp1_lattice.c -o "$$d/true" -lm; \
	 O3=$$("$$d/o3"); O0=$$("$$d/o0"); TR=$$("$$d/true" 2>"$$d/w.txt"); \
	 test "$$O3" = "$$O0" && test "$$O3" = "$$TR"; \
	 grep -Eq '^[0-9]+ numbers were asked for and 0 of them were wrong$$' "$$d/w.txt"; \
	 echo "$$O3"
