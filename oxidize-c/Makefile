# oxidize-c Makefile — canonical build system.
#
# Targets:
#   make / make build   — default CPU-only, dependency-free binary
#   make lib           — static library liboxidize-c.a
#   make test          — build + run vendored Criterion test_runner (ASan)
#   make manual-tests  — opt-in DFlash2 parity validators (real checkpoint)
#   make lint          — clang-tidy on library sources
#   make clean         — remove build artifacts
#   make avx512        — AVX-512 build (for .121 Cascade Lake)
#   make cuda          — CUDA backend build (OC_CUDA, for Modal L40S)
#   make vulkan        — Vulkan compute build (OC_VULKAN, needs glslc + libvulkan)
#
# C standard: C11 (-std=c11). No GNU extensions unless gated behind #ifdef.
# Baseline links only libc + libm + libpthread.

CC       ?= gcc
# Required public-header paths live in CPPFLAGS so a caller CFLAGS override
# cannot break the build.
CPPFLAGS += -Iinclude
CFLAGS   ?= -std=c11 -Wall -Wextra -Werror -O2
CFLAGS   += -ffp-contract=off
LDFLAGS  ?= -lm -lpthread
DEPFLAGS := -MMD -MP

# Library sources for the core, utilities, formats, model, compute, server,
# paged attention, backends, vision, mesh, and testable CLI arguments.
LIB_SRCS := $(wildcard src/core/*.c src/util/*.c src/format/*.c src/model/*.c \
                       src/compute/*.c src/autotune/*.c src/server/*.c \
                       src/paged/*.c src/backends/cuda_stub.c \
                       src/backends/vk.c \
                       src/backends/gpu_dispatch.c \
                       src/backends/backend.c \
                       src/vision/*.c src/mesh/*.c \
                       src/cluster/*.c src/validation/*.c src/video/*.c) \
                       src/cli/args.c src/cli/commands.c
LIB_OBJS := $(LIB_SRCS:.c=.o)

# Binary source for the CLI entrypoint.
BIN_SRCS := src/cli/main.c
BIN_OBJS := $(BIN_SRCS:.c=.o)

# Default: build the binary.
build: oxidize-c

oxidize-c: $(LIB_OBJS) $(BIN_OBJS)
	$(CC) $(CPPFLAGS) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# Static library (useful for downstream linking + the CLI/server features).
lib: liboxidize-c.a
liboxidize-c.a: $(LIB_OBJS)
	ar rcs $@ $^

# Tokenizer-only driver (GGUF metadata only, no weights) for parity checks:
#   ./oc-tokenize MODEL.gguf < hex-lines ; see scripts/tokenizer_parity.py
oc-tokenize: scripts/oc_tokenize.c $(LIB_OBJS)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(DEPFLAGS) -o $@ scripts/oc_tokenize.c $(LIB_OBJS) $(LDFLAGS)

# Token-id eval/bench driver: greedy top-5 logprob dumps for parity against
# llama.cpp goldens, plus llama-bench style pp/tg timing (scripts/oc_eval.c).
oc-eval: scripts/oc_eval.c $(LIB_OBJS)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(DEPFLAGS) -o $@ scripts/oc_eval.c $(LIB_OBJS) $(LDFLAGS)

# Vendored Criterion (MIT) test framework — see tests/criterion/README.md.
# Each tests/test_<module>.c uses Criterion's Test(Suite, Case) macro for
# auto-registration; Criterion provides main(), so no separate runner.c is
# needed. One test_<module>.c per src/<module>.c (see CONTRIBUTING.md).
CRITERION_DIR      := tests/criterion
CRITERION_INCLUDE  := $(CRITERION_DIR)/include
CRITERION_ARCHIVE  := $(CRITERION_DIR)/lib/libcriterion.a

# The checked-in archive is built for Linux.  macOS CI links Homebrew's native
# Criterion build while continuing to compile against the vendored headers.
ifeq ($(shell uname -s),Darwin)
CRITERION_DEPS :=
CRITERION_LINK := $(shell pkg-config --libs criterion)
else
CRITERION_DEPS := $(CRITERION_ARCHIVE)
CRITERION_LINK := $(CRITERION_ARCHIVE)
endif

# ASan + UBSan for leak/UB detection in tests (valgrind not installed locally).
# Criterion needs pthreads, dynamic loading, and math.  Linux additionally
# needs librt for its POSIX shared-memory implementation; macOS provides the
# same APIs through libSystem and has no separate librt.
# SANITIZE=0 builds the harness without sanitizers for hosts where libasan
# is not installed (e.g. minimal containers). Those objects use a .nosan.o
# suffix so the sanitized and plain variants never mix in the object tree.
SANITIZE ?= 1
ifeq ($(SANITIZE),0)
TEST_SANITIZE_FLAGS :=
SAN_SUFFIX   := nosan
else
TEST_SANITIZE_FLAGS := -fsanitize=address,undefined
SAN_SUFFIX   := asan
endif

TEST_SRCS := $(wildcard tests/test_*.c)
# Test objects carry the sanitizer suffix too, so flipping SANITIZE can
# never reuse a test object built with the other mode's flags.
TEST_OBJS := $(TEST_SRCS:.c=.$(SAN_SUFFIX).o)
# Both variants, for `clean` and dep coverage regardless of SANITIZE.
ALL_SAN_OBJS := $(addsuffix .asan.o,$(basename $(TEST_SRCS) $(LIB_SRCS))) \
                $(addsuffix .nosan.o,$(basename $(TEST_SRCS) $(LIB_SRCS)))
TEST_CFLAGS := -std=c11 -Wall -Wextra -Wno-format-zero-length \
               $(TEST_SANITIZE_FLAGS) -fno-omit-frame-pointer -g -O0 \
               -ffp-contract=off -DOC_TESTING \
               -I$(CRITERION_INCLUDE)
# Darwin hides mkdtemp/mkstemp-family declarations unless _DARWIN_C_SOURCE
# is set; several test files use them under strict _POSIX_C_SOURCE.
ifeq ($(shell uname -s),Darwin)
TEST_CFLAGS += -D_DARWIN_C_SOURCE
endif
TEST_SYSTEM_LIBS := -lm -lpthread -ldl
ifneq ($(shell uname -s),Darwin)
TEST_SYSTEM_LIBS += -lrt
endif
TEST_LDFLAGS := $(TEST_SYSTEM_LIBS) $(TEST_SANITIZE_FLAGS)

# Sanitizer-instrumented library objects (stems: src/core/error.c -> src/core/error.asan.o).
LIB_ASAN_OBJS := $(LIB_SRCS:.c=.$(SAN_SUFFIX).o)
DEP_FILES := $(LIB_OBJS:.o=.d) $(BIN_OBJS:.o=.d) \
             $(ALL_SAN_OBJS:.o=.d) \
             oc-tokenize.d oc-eval.d

# The real runner is sanitizer-suffixed so flipping SANITIZE can never
# leave test_runner linked against the other mode's objects; the plain
# test_runner name CI and `make test` invoke is a fresh copy.
test_runner.$(SAN_SUFFIX): $(TEST_OBJS) $(LIB_ASAN_OBJS) $(CRITERION_DEPS)
	$(CC) $(CPPFLAGS) $(TEST_CFLAGS) -o $@ $(TEST_OBJS) $(LIB_ASAN_OBJS) $(CRITERION_LINK) $(TEST_LDFLAGS)

test_runner: test_runner.$(SAN_SUFFIX)
	cp -f $< $@

# Build library objects with the configured sanitizer level for the test_runner.
src/%.asan.o: src/%.c
	$(CC) $(CPPFLAGS) $(TEST_CFLAGS) $(DEPFLAGS) -c -o $@ $<

src/%.nosan.o: src/%.c
	$(CC) $(CPPFLAGS) $(TEST_CFLAGS) $(DEPFLAGS) -c -o $@ $<

tests/%.asan.o: tests/%.c
	$(CC) $(CPPFLAGS) $(TEST_CFLAGS) $(DEPFLAGS) -c -o $@ $<

tests/%.nosan.o: tests/%.c
	$(CC) $(CPPFLAGS) $(TEST_CFLAGS) $(DEPFLAGS) -c -o $@ $<

# oxk_avx2.c mixes AVX2/FMA/F16C intrinsics with per-function target
# attributes; some GCC versions (observed on GCC 13, Ubuntu 24.04) fail to
# inline the intrinsic headers when the file is compiled for the baseline
# target even though every function carries the right attribute. Compiling
# the whole translation unit for x86-64-v3 sidesteps that, and is safe here
# because every function in the file requires AVX2 anyway.
OXK_AVX2_FLAGS :=
ifneq (,$(filter x86_64% i386% i486% i586% i686%,$(shell $(CC) -dumpmachine)))
OXK_AVX2_FLAGS := -mavx2 -mfma -mf16c
endif

src/compute/oxk_avx2.o: src/compute/oxk_avx2.c
	$(CC) $(CPPFLAGS) $(CFLAGS) $(OXK_AVX2_FLAGS) $(DEPFLAGS) -c -o $@ $<

src/compute/oxk_avx2.asan.o: src/compute/oxk_avx2.c
	$(CC) $(CPPFLAGS) $(TEST_CFLAGS) $(OXK_AVX2_FLAGS) $(DEPFLAGS) -c -o $@ $<

src/compute/oxk_avx2.nosan.o: src/compute/oxk_avx2.c
	$(CC) $(CPPFLAGS) $(TEST_CFLAGS) $(OXK_AVX2_FLAGS) $(DEPFLAGS) -c -o $@ $<

# Default object rule (no ASan).
src/%.o: src/%.c
	$(CC) $(CPPFLAGS) $(CFLAGS) $(DEPFLAGS) -c -o $@ $<

# oxk_avx2's GEMV kernels are the prefill hot path: keep the explicit -O3
# they had via the optimize() attribute (removed because it broke the
# target() attribute on GCC) scoped to this file rather than project-wide.
src/compute/oxk_avx2.o: CFLAGS += -O3
src/compute/oxk_avx2.asan.o src/compute/oxk_avx2.nosan.o: TEST_CFLAGS += -O3

-include $(DEP_FILES)

# Test filtering: `make test TEST_FILTER=<pattern>` runs only matching tests.
# Pattern conventions (validated by scrutiny + the validation contract):
#   * test_<suite>_<case_prefix>   → criterion filter `<suite>/<case_prefix>*`
#     e.g. TEST_FILTER=test_gguf_v3_header → --filter 'gguf/v3_header*'
#   * <suite>/<case> or <suite>/<case>*  → passed through to criterion verbatim
#   * any other pattern                  → passed through to criterion verbatim
# When TEST_FILTER is empty (default), all tests run.
TEST_FILTER ?=
# Homebrew Criterion on macOS defaults to parallel jobs. That deadlocks
# under ASan (GitHub macos-latest hung until the 6h job limit).
ifeq ($(shell uname -s),Darwin)
TEST_RUNNER_ARGS := --jobs 1
else
TEST_RUNNER_ARGS :=
endif

test: test_runner
	@if [ -z "$(TEST_FILTER)" ]; then \
		./test_runner $(TEST_RUNNER_ARGS); \
	else \
		f="$(TEST_FILTER)"; \
		case "$$f" in \
			test_*_*) \
				s="$${f#test_}"; \
				suite="$${s%%_*}"; \
				case_prefix="$${s#*_}"; \
				./test_runner $(TEST_RUNNER_ARGS) --filter "$$suite/$$case_prefix*" ;; \
			*) \
				./test_runner $(TEST_RUNNER_ARGS) --filter "$$f" ;; \
		esac; \
	fi

# Manual (opt-in) parity validators: DFlash2 single-step + multi-step against
# gold .npy artifacts generated by the PyTorch reference (dflash2_ref.py in
# the mission workspace). Not part of `make test` because they need the real
# 2.35 GB checkpoint and the generated gold tensors. Usage:
#   make manual-tests VAL_DIR=/tmp CKPT_DIR=/path/to/dflash2-checkpoint
# VAL_DIR: dir holding dflash2_val_*.npy / dflash2_ms_*.npy gold artifacts.
# CKPT_DIR: the DFlash2 checkpoint directory (model.safetensors + config.json).
#   Falls back to $OXIDIZE_DFLASH2_CKPT when not passed on the command line;
#   if neither is set the target refuses to run (the validators would
#   otherwise silently use a developer-specific cache path).
# Each validator prints PASS and exits 0 on token-identical output.
VAL_DIR ?= /tmp
CKPT_DIR ?= $(OXIDIZE_DFLASH2_CKPT)
manual-tests: $(LIB_OBJS)
	@if [ -z "$(CKPT_DIR)" ]; then \
		echo "manual-tests: CKPT_DIR is required (checkpoint dir with model.safetensors + config.json, or set OXIDIZE_DFLASH2_CKPT)" >&2; \
		exit 2; \
	fi
	@if [ -z "$(wildcard tests/manual_*.c)" ]; then \
		echo "manual-tests: no tests/manual_*.c validators found — refusing to report a vacuous PASS" >&2; \
		exit 2; \
	fi
	@for t in $(sort $(patsubst %.c,%,$(wildcard tests/manual_*.c))); do \
		echo "== $$t =="; \
		$(CC) $(CPPFLAGS) $(CFLAGS) -o /tmp/oxidize_manual_val $$t.c $(LIB_OBJS) $(LDFLAGS) || exit 1; \
		/tmp/oxidize_manual_val "$(VAL_DIR)" "$(CKPT_DIR)" || exit 1; \
	done
	@echo "manual validators: all PASS"

test-avx512: TEST_CFLAGS += -DOC_AVX512 -mavx512f -mavx512bw -mavx512dq \
                              -mavx512vl -mavx512vnni
test-avx512: clean test

# Lint: clang-tidy on library sources. Focused on bug-finding checks;
# stylistic checks (short names, braces-around-statements, etc.) are excluded
# to match the project's C style. The primary gate is -Wall -Wextra -Werror.
LINT_SOURCES := $(LIB_SRCS) $(BIN_SRCS) scripts/oc_eval.c scripts/oc_tokenize.c
LINT_CHECKS  := 'bugprone-*,clang-analyzer-*,performance-*,cert-*,misc-*,-misc-include-cleaner,-llvmlibc-*,-clang-analyzer-security.insecureAPI.DeprecatedOrUnsafeBufferHandling,-cert-err33-c,-bugprone-reserved-identifier,-bugprone-implicit-widening-of-multiplication-result,-bugprone-narrowing-conversions,-cert-dcl37-c,-cert-dcl51-cpp,-cert-int09-c,-performance-no-int-to-ptr'
lint:
	@if command -v clang-tidy >/dev/null 2>&1; then \
		echo "=== clang-tidy on $(LINT_SOURCES) ==="; \
		clang-tidy --checks=$(LINT_CHECKS) $(LINT_SOURCES) -- -std=c11 -Iinclude 2>&1; \
		status=$$?; \
		echo "=== clang-tidy exit: $$status ==="; \
		exit $$status; \
	else \
		echo "clang-tidy not found; build with -Wall -Wextra -Werror is the primary gate"; \
	fi

# AVX-512 build (for .121 Cascade Lake).
avx512: CFLAGS += -DOC_AVX512 -mavx512f -mavx512bw -mavx512dq -mavx512vl -mavx512vnni
avx512: clean oxidize-c

# CUDA build (for Modal L40S). NVCC compiles .cu files; cuda_stub.c excluded.
CUDA_LIB_SRCS := $(filter-out src/backends/cuda_stub.c,$(LIB_SRCS))
# Own suffix, like the Vulkan objects: OC_CUDA changes what backend.c and the
# Inkling files compile to, so `make` then `make cuda` must not reuse the
# CPU build's objects (that links the non-CUDA ink_gpu_* stubs twice).
CUDA_LIB_OBJS := $(CUDA_LIB_SRCS:.c=.cuda.o)

src/%.cuda.o: src/%.c
	$(CC) $(CPPFLAGS) $(CFLAGS) $(DEPFLAGS) -c -o $@ $<

src/compute/oxk_avx2.cuda.o: src/compute/oxk_avx2.c
	$(CC) $(CPPFLAGS) $(CFLAGS) -O3 $(OXK_AVX2_FLAGS) $(DEPFLAGS) -c -o $@ $<

-include $(CUDA_LIB_OBJS:.o=.d)
# bench_mma.cu is a standalone tool with its own main() — built ad hoc, not
# linked into oxidize-c.
CUDA_SRCS := $(filter-out src/backends/bench_mma.cu,$(wildcard src/backends/*.cu))
# `.cuo`, not `.cu.o`: the latter collides with make's builtin `%: %.o` link
# rule and produces "Circular src/backends/cuda.cu <- ...cu.o" warnings.
CUDA_OBJS := $(CUDA_SRCS:.cu=.cuo)

CUDA_HOME ?= /usr/local/cuda
# Prefer nvcc on PATH, else the toolkit's own copy: stock CUDA installs (and
# Colab/Kaggle images) do not put $(CUDA_HOME)/bin on PATH.
NVCC ?= $(shell command -v nvcc 2>/dev/null || echo $(CUDA_HOME)/bin/nvcc)
# Link libcudart from the toolkit that owns the selected nvcc, so a machine
# with several toolkits never compiles with one and links another. A distro
# nvcc in /usr/bin has no sibling lib64 with libcudart; fall back to
# $(CUDA_HOME) there. Override with CUDA_LIBDIR=... if both guesses miss.
# realpath does not search PATH, so resolve a bare `NVCC=nvcc` first.
NVCC_TOOLKIT := $(patsubst %/bin/nvcc,%,$(realpath $(firstword $(shell command -v $(NVCC) 2>/dev/null) $(NVCC))))
CUDA_LIBDIR ?= $(or $(patsubst %/,%,$(dir $(firstword $(wildcard \
                   $(NVCC_TOOLKIT)/lib64/libcudart.so \
                   $(NVCC_TOOLKIT)/targets/*/lib/libcudart.so)))),$(CUDA_HOME)/lib64)

# Target architectures. Without -gencode, nvcc emits its default arch only, so
# every kernel is JIT-recompiled at load on a modern card and sm_61+
# intrinsics (notably __dp4a, which the quantized matvec wants) are
# unavailable. Ship a fatbin covering the cards we actually run on: Pascal
# (61), Volta (70), T4 (75), A100 (80), A10G/A10/3090 (86), L4/L40S/4090 (89),
# H100 (90), B200 (100), RTX 50xx (120).
#
# Each toolkit only accepts a window of these: CUDA 13 dropped everything
# below sm_75, and CUDA 12.0-12.7 predate sm_100/sm_120. The requested list
# is therefore intersected with what this nvcc reports via --list-gpu-code,
# so the same `make cuda` works on CUDA 11.8 through 13.x instead of failing
# with "Unsupported gpu architecture".
#
# Override with e.g. `make cuda CUDA_ARCHS=89` for a faster single-arch build,
# or `make cuda CUDA_ARCHS=native` to build only for the GPUs in this machine.
CUDA_ARCHS ?= 61 70 75 80 86 89 90 100 120
ifeq ($(strip $(CUDA_ARCHS)),native)
NVCC_GENCODE := -arch=native
CUDA_ARCHS_BUILD := native
else
NVCC_SUPPORTED_ARCHS := $(shell $(NVCC) --list-gpu-code 2>/dev/null | sed -n 's/^sm_\([0-9]*\)$$/\1/p')
# Old nvcc without --list-gpu-code: trust the requested list as-is.
CUDA_ARCHS_BUILD := $(if $(NVCC_SUPPORTED_ARCHS),$(filter $(NVCC_SUPPORTED_ARCHS),$(CUDA_ARCHS)),$(CUDA_ARCHS))
NVCC_GENCODE := $(foreach a,$(CUDA_ARCHS_BUILD),-gencode arch=compute_$(a),code=sm_$(a))
# PTX from the *lowest* arch, not the highest: PTX JITs forward onto any newer
# card, so the lowest arch's PTX covers everything above it. Emitting it for
# the highest arch instead would only help cards newer than our newest target.
NVCC_GENCODE += -gencode arch=compute_$(firstword $(CUDA_ARCHS_BUILD)),code=compute_$(firstword $(CUDA_ARCHS_BUILD))
endif

cuda: CFLAGS := -std=c11 -Wall -Wextra -Werror -O2 -ffp-contract=off -DOC_CUDA
# -std=c11 deliberately omitted from -Xcompiler: nvcc drives a C++ host
# compiler for .cu files, which warns that c11 is not a valid C++ standard.
# -Werror applies to the host side so `make cuda` is as strict as `make build`.
cuda: NVCC_FLAGS := -O2 -Iinclude -DOC_CUDA $(NVCC_GENCODE) \
                    -Xcompiler -Wall,-Wextra,-Werror
# -no-pie: nvcc emits non-PIC device-stub objects, but distributions that
# default gcc to PIE (Ubuntu 22.04, which the CUDA images are built on) then
# refuse to link them against the PIE C objects:
#   relocation R_X86_64_32 against `.rodata.str1.1' can not be used when
#   making a PIE object
# Linking the executable non-PIE is the right side to fix: it costs only ASLR
# on the binary itself, whereas rebuilding every C object as -fPIE just to
# accommodate the device stubs would apply to the CPU build too.
cuda: LDFLAGS := -lm -lpthread -L$(CUDA_LIBDIR) -lcudart -lstdc++ -no-pie
cuda: cuda-check-archs $(CUDA_LIB_OBJS) $(CUDA_OBJS) $(BIN_OBJS)
	gcc $(CPPFLAGS) $(CFLAGS) -no-pie -o oxidize-c $(CUDA_LIB_OBJS) $(CUDA_OBJS) $(BIN_OBJS) $(LDFLAGS)

# Fail early with a readable message instead of nvcc's, and say which archs
# the binary will carry (a card outside this list gets PTX JIT at best).
cuda-check-archs:
	@if [ -z "$(strip $(CUDA_ARCHS_BUILD))" ]; then \
		echo "make cuda: none of CUDA_ARCHS='$(CUDA_ARCHS)' is supported by $(NVCC)" >&2; \
		echo "  nvcc supports: $(NVCC_SUPPORTED_ARCHS)" >&2; \
		exit 2; \
	fi
	@echo "make cuda: building for sm_$(CUDA_ARCHS_BUILD) with $(NVCC), libcudart from $(CUDA_LIBDIR)"

# Device objects depend on the exact nvcc command line, so changing
# CUDA_ARCHS or switching toolkits rebuilds them. The stamp is rewritten only
# when that command line changes, which keeps incremental builds incremental.
# The arch check is order-only so `make cuda -j` validates before any nvcc
# starts, without the always-run phony target forcing rebuilds.
CUDA_FLAGS_STAMP := src/backends/.cuda_flags
$(CUDA_FLAGS_STAMP): FORCE | cuda-check-archs
	@echo '$(NVCC) $(NVCC_FLAGS)' | cmp -s - $@ || echo '$(NVCC) $(NVCC_FLAGS)' > $@

$(CUDA_OBJS): | cuda-check-archs

%.cuo: %.cu $(CUDA_FLAGS_STAMP)
	$(NVCC) $(NVCC_FLAGS) -c -o $@ $<

# Vulkan build (OC_VULKAN). Compute shaders are compiled by glslc into SPIR-V
# word arrays (*.spv.h) that the C sources include. VULKAN_INCLUDE names a
# header prefix when the Vulkan headers are not installed system-wide, e.g.
#   make vulkan VULKAN_INCLUDE=$$HOME/vulkan-prefix/include
GLSLC          ?= glslc
VULKAN_INCLUDE ?=
VK_CPPFLAGS    := $(if $(VULKAN_INCLUDE),-isystem $(VULKAN_INCLUDE)) -DOC_VULKAN
VK_SHADERS     := $(wildcard src/backends/vk_shaders/*.comp)
VK_SPV         := $(VK_SHADERS:.comp=.spv.h)
VK_LIB_OBJS    := $(LIB_SRCS:.c=.vk.o)

src/backends/vk_shaders/%.spv.h: src/backends/vk_shaders/%.comp $(wildcard src/backends/vk_shaders/*.glsl)
	$(GLSLC) --target-env=vulkan1.3 -O -mfmt=c -o $@ $<

src/%.vk.o: src/%.c | $(VK_SPV)
	$(CC) $(CPPFLAGS) $(VK_CPPFLAGS) $(CFLAGS) $(DEPFLAGS) -c -o $@ $<

src/compute/oxk_avx2.vk.o: src/compute/oxk_avx2.c
	$(CC) $(CPPFLAGS) $(VK_CPPFLAGS) $(CFLAGS) -O3 $(OXK_AVX2_FLAGS) $(DEPFLAGS) -c -o $@ $<

vulkan: $(VK_LIB_OBJS) $(BIN_OBJS)
	$(CC) $(CPPFLAGS) $(CFLAGS) -o oxidize-c $(VK_LIB_OBJS) $(BIN_OBJS) $(LDFLAGS) -lvulkan

# Kernel benchmark + CPU parity check for the Vulkan shaders.
oc-vkbench: scripts/oc_vkbench.c $(VK_LIB_OBJS) | $(VK_SPV)
	$(CC) $(CPPFLAGS) $(VK_CPPFLAGS) $(CFLAGS) $(DEPFLAGS) -o $@ scripts/oc_vkbench.c $(VK_LIB_OBJS) $(LDFLAGS) -lvulkan

-include $(VK_LIB_OBJS:.o=.d) oc-vkbench.d

clean:
	rm -f $(LIB_OBJS) $(BIN_OBJS) $(ALL_SAN_OBJS) \
	      $(TEST_SRCS:.c=.o) $(TEST_SRCS:.c=.d) \
	      $(CUDA_OBJS) $(CUDA_FLAGS_STAMP) $(CUDA_LIB_OBJS) $(CUDA_LIB_OBJS:.o=.d) \
	      $(VK_LIB_OBJS) $(VK_LIB_OBJS:.o=.d) $(VK_SPV) oc-vkbench \
	      $(DEP_FILES) \
	      oxidize-c oc-tokenize oc-eval test_runner test_runner.* liboxidize-c.a

.PHONY: build lib test lint clean avx512 cuda cuda-check-archs vulkan manual-tests FORCE
FORCE:
