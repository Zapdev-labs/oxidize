# Contributing to oxidize-c

This document records the conventions every contributor (human or agent)
follows when changing the C11 engine in `oxidize-c/`.

## Build & test commands

| Command            | What it does                                                      |
|--------------------|-------------------------------------------------------------------|
| `make` / `make build` | Default CPU-only build (libc only) → `./oxidize-c`            |
| `make test`        | Build + run the Criterion test suite → `./test_runner`            |
| `make manual-tests` | Run opt-in DFlash2 parity validators (checkpoint required)          |
| `make lint`        | clang-tidy on `src/**/*.c`                                        |
| `make lib`         | Static library `liboxidize-c.a`                                  |
| `make clean`       | Remove all build artifacts                                        |
| `make avx512`      | AVX-512 BW+VNNI build                                             |
| `make cuda`        | CUDA backend build (`OC_CUDA`, needs `nvcc`)                      |
| `make vulkan`      | Vulkan compute build (`OC_VULKAN`, needs `glslc` + `libvulkan`)   |

The canonical build is `make` (no flags) — it must link only against libc,
libm, libpthread. Every optional backend (`OC_CUDA`, `OC_VULKAN`, `OC_METAL`,
`OC_WEBGPU`, `OC_ROCM`, `OC_AVX512`) is gated behind a build flag.

## C conventions

- **Standard:** C11 (`-std=c11`). No GNU extensions unless gated behind
  `#ifdef`.
- **Naming:** `OcPascalCase` for types, `oc_snake_case` for functions,
  `OC_SCREAMING_CASE` for macros/enums.
- **Headers:** public in `include/oxidize/`, private in `src/`. Use
  `#pragma once`.
- **Errors:** return `OcError` from all public functions. Never `exit()` on
  recoverable errors. `assert()` only in `#ifdef OC_DEBUG` blocks.
- **Memory:** `OcArena` for model-lifetime allocations; `mmap` for GGUF
  weights; `free()` only for short-lived allocations.
- **SIMD:** never call intrinsics directly outside `src/core/simd_*.c`.
  Use the dispatched function pointers from `core/simd.c`.
- **Logging:** `oc_log(level, fmt, ...)` with `OX_LOG_LEVEL` env filter. No
  `printf` in library code.

## Test conventions

The test framework is **Criterion 2.4.3** (MIT), vendored at
`tests/criterion/` (see `tests/criterion/README.md` for provenance and
update instructions).

### File layout (one test file per source file)

Every `src/<module>.c` source file MUST have a paired
`tests/test_<module>.c` test file. For example:

```
src/core/error.c       -> tests/test_error.c
src/core/arena.c       -> tests/test_arena.c
src/util/bytes.c       -> tests/test_bytes.c
src/format/gguf.c      -> tests/test_gguf.c
src/compute/kv_cache.c -> tests/test_kv_cache.c
```

When a source file has no testable units yet (e.g. a stub), still create the
paired `tests/test_<module>.c` with at least one smoke `Test(module, stub)`
case so `make test` reflects the file's existence.

`tests/test_smoke.c` is the permanent harness sanity check — it verifies
that the Criterion framework itself is wired up correctly. Keep it; do not
delete it.

### Test authoring rules

1. **Use the Criterion API.** Each test is declared with the
   `Test(suite, case)` macro. Criterion auto-registers it; you do not need
   a separate runner or registration boilerplate.

   ```c
   #include <criterion/criterion.h>
   #include "oxidize/error.h"

   Test(error, msg_returns_ok)
   {
       cr_assert_str_eq(oc_error_msg(OC_OK), "ok", "expected 'ok'");
   }
   ```

2. **Use Criterion assertions, not `assert()`/`printf`.**
   - `cr_assert(cond, fmt, ...)` — abort the test on failure.
   - `cr_expect(cond, fmt, ...)` — record a failure but keep running.
   - `cr_assert_eq(a, b, fmt, ...)`, `cr_assert_ne`, `cr_assert_str_eq`,
     `cr_assert_null`, `cr_assert_not_null`, `cr_assert_lt/le/gt/ge`, etc.
     (see `tests/criterion/include/criterion/assert.h` for the full set).

3. **No `main()` in test files.** Criterion provides `main()` via
   `libcriterion.a`. The `make test` target compiles every `tests/test_*.c`
   into a single `test_runner` binary and links it against
   `tests/criterion/lib/libcriterion.a`.

4. **ASan + UBSan.** Tests are compiled with
   `-fsanitize=address,undefined`. Any new test must be ASan-clean. On a
   host without libasan, `make test SANITIZE=0` builds the same suite
   without sanitizers; CI still runs the sanitized build.

5. **Test isolation.** Criterion forks each test into its own process by
   default. Global state changes in one test do not leak into another. Do
   not rely on cross-test ordering.

6. **Naming.** `Test(<module>, <behavior>)` where `<module>` matches the
   source file's basename (e.g. `Test(arena, alloc_returns_aligned)` for
   `src/core/arena.c`). One logical assertion-group per `Test` case; split
   distinct behaviors into separate cases.

### Running tests

```bash
make test                # build + run all tests
make test SANITIZE=0     # same, without ASan/UBSan (no libasan needed)
./test_runner             # run already-built test_runner
./test_runner --help      # Criterion's flag reference
./test_runner --filter "error/*"   # run only tests in the "error" suite
./test_runner --list      # list all registered tests
./test_runner --verbose 2 # increase verbosity (0=quiet, 1=normal, 2=verbose)
./test_runner --jobs 3    # cap parallel workers
```

Each Criterion worker can peak near 3 GB. The default worker count will run a
32 GB machine out of memory, so pass `--jobs 3` (or lower) there, or use
`--filter` for a targeted run.

### Adding a new test file

1. Create `tests/test_<module>.c` (where `<module>` matches the source file
   basename, e.g. `test_gguf.c` for `src/format/gguf.c`).
2. `#include <criterion/criterion.h>` first, then the project header under
   test (`#include "oxidize/<module>.h"`), then system headers.
3. Declare one `Test(<module>, <case>)` per behavior.
4. Run `make test`. The `tests/test_*.c` wildcard in the Makefile will pick
   it up automatically — no Makefile edits needed.

### Fixtures and parity tests

Small binary fixtures live in `tests/fixtures/` and are opened by a path
relative to `oxidize-c/`, which is where `make test` runs. Keep them tiny:
anything that needs a real model belongs in `make manual-tests` or a script.

For numeric code, prefer a parity test against a captured reference (a
llama.cpp golden, or a scalar implementation of the same kernel). Tolerance:
0 for integer paths, at most 1e-4 relative for floating-point paths.

## Commit conventions

- **Branches:** work on a topic branch (`oxidize-c/<topic>`) and open a pull
  request against `master`.
- **Subject:** `oxidize-c: <what changed>`, or `oxidize-c/tests: ...` for
  test-only changes.
- **Staging:** add specific paths. Never `git add -A`; leave unrelated
  changes out of the commit.
- **Performance claims** need a benchmark in the pull request description.

## Coding guidelines

- **llama.cpp is the reference** for GGUF semantics, tokenizer behavior and
  logits. Novel optimization belongs in the kernel layer (SIMD, CUDA, Vulkan).
- **Bit-exact kernels.** A SIMD or GPU kernel must match its scalar reference:
  exactly for integer paths, within 1e-4 relative for floating point.
- **Config + Error + core type** per subsystem (`OcXxxConfig`, an `OcError`
  return, and the main struct).
- **Flat module system** via the `oc.h` umbrella header.
- **Provenance comments.** Many files say "port of `oxidize-core/src/...`".
  That is the Rust engine this code was ported from. It is no longer in the
  tree; the git tag `pre-c-only` has it.
