# skv-engine: shared-library variants, the C test matrix, sanitizers, the concurrency stress test
# and the shard fuzzer. GNU make + gcc (C99, POSIX, x86-64 Linux).
#
#   make                 native library                      $(OUT)/libskv_engine.so
#   make variants        portable vnni / avx2 / scalar libraries (the Python loader picks one)
#   make test            C unit tests on every SIMD variant this CPU can run + the no-OpenMP build
#   make asan            unit tests, stress test and fuzzer under ASan + UBSan (incl. float-cast-overflow)
#   make tsan            stress test under ThreadSanitizer (no-OpenMP and OpenMP builds)
#   make stress          16-session concurrent stress test (optimised build)
#   make fuzz            1,000 mutated shards, fork-isolated, ASan + UBSan build
#   make check           all of the above
#
# Overridable: OUT (build directory), SKV_TEST_TMP (temporary shards), STRESS_ARGS, FUZZ_ARGS.
# -ffp-contract=off keeps every float64 expression exactly as written: results are bit-identical
# across the variants, thread counts, and RAM vs mmap engines.

ifeq ($(origin CC),default)
CC := gcc
endif
OUT ?= build
SKV_TEST_TMP ?= /tmp
STRESS_ARGS ?= --sessions 16 --tokens 400 --live-gens 8
FUZZ_ARGS ?= --n 1000

WARN := -std=c99 -Wall -Wextra -Werror -pedantic -ffp-contract=off
INC := -Iinclude -Isrc
LIBS := -lm -lpthread
SRC := src/skv_engine.c
HDRS := include/skv_engine.h src/skv_shard_format.h

SANF := -O1 -g -fno-omit-frame-pointer
CF_vnni := -O3 -march=x86-64-v4 -mavx512vnni -fopenmp
CF_avx2 := -O3 -march=x86-64-v3 -fopenmp
CF_scalar := -O3 -march=x86-64 -DSKV_FORCE_SCALAR -fopenmp
CF_native := -O3 -march=native -fopenmp
CF_noomp := -O3 -march=native -Wno-unknown-pragmas
CF_asan := $(SANF) -march=native -fopenmp -fsanitize=address,undefined,float-cast-overflow -fno-sanitize-recover=all
CF_tsan := $(SANF) -march=native -Wno-unknown-pragmas -fsanitize=thread
CF_tsanomp := $(SANF) -march=native -fopenmp -fsanitize=thread

ASAN_ENV := ASAN_OPTIONS=detect_leaks=1:abort_on_error=0:check_initialization_order=1 \
            UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1
TSAN_ENV := TSAN_OPTIONS=halt_on_error=1:second_deadlock_stack=1:report_signal_unsafe=0
RUN_ENV := SKV_TEST_TMP=$(SKV_TEST_TMP) OMP_WAIT_POLICY=PASSIVE

HAVE_VNNI := $(shell grep -qw avx512_vnni /proc/cpuinfo 2>/dev/null && grep -qw avx512bw /proc/cpuinfo && grep -qw avx512vl /proc/cpuinfo && echo 1)
HAVE_AVX2 := $(shell grep -qw avx2 /proc/cpuinfo 2>/dev/null && grep -qw fma /proc/cpuinfo && grep -qw f16c /proc/cpuinfo && echo 1)
TEST_VARIANTS := native noomp scalar $(if $(HAVE_AVX2),avx2) $(if $(HAVE_VNNI),vnni)

.PHONY: all lib variants test asan tsan stress fuzz check clean
.SECONDARY:

all: lib

$(OUT):
	mkdir -p $(OUT)

lib: $(OUT)/libskv_engine.so

$(OUT)/libskv_engine.so: $(SRC) $(HDRS) | $(OUT)
	$(CC) $(CF_native) $(WARN) $(INC) -fPIC -shared $(SRC) -o $@ $(LIBS)

variants: $(OUT)/libskv_engine_vnni.so $(OUT)/libskv_engine_avx2.so $(OUT)/libskv_engine_scalar.so

$(OUT)/libskv_engine_%.so: $(SRC) $(HDRS) | $(OUT)
	$(CC) $(CF_$*) $(WARN) $(INC) -fPIC -shared $(SRC) -o $@ $(LIBS)

$(OUT)/test_engine_%: $(SRC) $(HDRS) tests/c/test_engine.c tests/c/test_world.h tests/c/test_v2.h tests/c/test_simd_ivf.h | $(OUT)
	$(CC) $(CF_$*) $(WARN) $(INC) $(SRC) tests/c/test_engine.c -o $@ $(LIBS)

$(OUT)/stress_%: $(SRC) $(HDRS) tests/c/stress_concurrency.c tests/c/test_world.h | $(OUT)
	$(CC) $(CF_$*) $(WARN) $(INC) $(SRC) tests/c/stress_concurrency.c -o $@ $(LIBS)

$(OUT)/fuzz_%: $(SRC) $(HDRS) tests/c/fuzz_shard.c tests/c/test_world.h | $(OUT)
	$(CC) $(CF_$*) $(WARN) $(INC) $(SRC) tests/c/fuzz_shard.c -o $@ $(LIBS)

test: $(addprefix $(OUT)/test_engine_,$(TEST_VARIANTS))
	@set -e; for v in $(TEST_VARIANTS); do \
	  echo "== unit tests [$$v]"; $(RUN_ENV) $(OUT)/test_engine_$$v; done

asan: $(OUT)/test_engine_asan $(OUT)/stress_asan $(OUT)/fuzz_asan
	@echo "== unit tests [asan+ubsan]"; $(RUN_ENV) $(ASAN_ENV) $(OUT)/test_engine_asan
	@echo "== stress [asan+ubsan]"; $(RUN_ENV) $(ASAN_ENV) $(OUT)/stress_asan $(STRESS_ARGS)
	@echo "== fuzz [asan+ubsan]"; $(RUN_ENV) $(ASAN_ENV) $(OUT)/fuzz_asan $(FUZZ_ARGS)

tsan: $(OUT)/stress_tsan $(OUT)/stress_tsanomp $(OUT)/test_engine_tsan
	@echo "== unit tests [tsan]"; $(RUN_ENV) $(TSAN_ENV) $(OUT)/test_engine_tsan
	@echo "== stress [tsan, no OpenMP]"; $(RUN_ENV) $(TSAN_ENV) $(OUT)/stress_tsan $(STRESS_ARGS)
	@echo "== stress [tsan, OpenMP, 1 thread per step]"; $(RUN_ENV) $(TSAN_ENV) $(OUT)/stress_tsanomp $(STRESS_ARGS)

stress: $(OUT)/stress_native
	@echo "== stress [native]"; $(RUN_ENV) $(OUT)/stress_native $(STRESS_ARGS)

fuzz: $(OUT)/fuzz_asan
	@echo "== fuzz [asan+ubsan]"; $(RUN_ENV) $(ASAN_ENV) $(OUT)/fuzz_asan $(FUZZ_ARGS)

check: lib variants test asan tsan stress

clean:
	rm -rf $(OUT)
