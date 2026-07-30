# Coverage-guided fuzzing (libFuzzer)

`fuzz_paged_kv_cache.cpp` is a libFuzzer harness for `PagedKVCache`,
stronger than the uniform-random fuzzer in `tests/host/test_fuzz_paged_kv_cache.cpp`
because it uses compiler-inserted coverage feedback to actively mutate
inputs toward *new code paths*, not just re-roll a fixed random
distribution.

## Requirements

Needs **clang**, not g++ (libFuzzer is a clang/LLVM feature). On
Debian/Ubuntu:
```bash
apt-get install --no-install-recommends clang-18 libclang-rt-18-dev
```

## Build & run

```bash
clang++-18 -std=c++20 -g -O1 -fsanitize=fuzzer,address,undefined \
  -Iinclude fuzz/fuzz_paged_kv_cache.cpp -o fuzz_pkv
mkdir -p corpus
./fuzz_pkv -max_total_time=120 -max_len=256 corpus/
```

## Results from this session

- ~978,000 executions in a 90-second run (first pass) + ~307,000 in a
  20-second run (second pass, corpus already primed) -- roughly
  1.3 million total executions.
- Coverage plateaued at 656 unique edges / 3818 features -- the fuzzer
  stopped finding new code paths, indicating it had thoroughly explored
  what's reachable through this harness's opcode interpreter.
- **Zero crashes, zero invariant violations.**

## Reproducing a crash (if you find one)

libFuzzer writes failing inputs to files named `crash-<hash>` in the
current directory. Reproduce and debug with:
```bash
./fuzz_pkv crash-<hash>
```
This re-runs `LLVMFuzzerTestOneInput` on exactly that byte sequence
under the same sanitizers, so you'll get the same stack trace
deterministically.
