# Design Decisions

This page documents the key choices made during development and why, including things that didn't work and what we learned.

---

## Why llama.cpp as the base?

llama.cpp is the dominant C++ LLM inference stack with a clean backend abstraction (`ggml_backend`). The backend API is well-defined: implement `supports_op`, `graph_compute`, and a few lifecycle functions, and the rest of the inference pipeline works unchanged. This meant we could focus entirely on NPU dispatch without reimplementing tokenisers, KV cache, sampling, or model loading.

---

## Why XRT for NPU dispatch?

XRT (Xilinx Runtime) is the standard userspace API for XDNA/AIE hardware on Linux. It provides:
- DMA buffer management (xclBOAlloc, xclSyncBO)
- Kernel run submission and wait
- Device enumeration and context creation

The alternative would be direct IOCTL to the `amdxdna` kernel driver, which has an unstable interface. XRT abstracts this.

---

## Why int8 quantisation?

The xclbin kernels are compiled for int8 input with int32 accumulation (`dtype_in=i8 dtype_out=i32`). This matches GGML Q4 quantised weights well — Q4 weights are already low-precision, and int8 is the precision the XDNA2 matrix engine runs natively. Float16 or bfloat16 paths would require different xclbin compilation and different kernel types.

int8 does introduce quantisation error vs float16, but at Q4_K_M weight precision the additional int8 activation quantisation is not perceptible in output quality.

---

## Why per-row weight caching?

The weight tensors (model parameters) don't change between tokens. Quantising them on every call would be wasteful — especially at decode time where the activation has only 1 or a few rows but the weight matrix may have 14336 rows. The cache is keyed by tensor pointer, so when the same weight tensor is passed again, we skip re-quantisation.

On the first token (prefill), all weights are quantised and cached. Every subsequent token reuses cached int8 weights. The cache lives in CPU memory alongside XRT DMA buffers.

---

## Why weight tile pre-staging (Phase 10)?

Phase 9 profiling showed 280 µs per-dispatch bo_a DMA cost (8 MB weight tile copy + sync). Since weights don't change between tokens, this DMA was redundant after the first token.

Phase 10 replaced the per-dispatch `bo_a` with a lazily-populated cache of pre-staged XRT buffer objects (`WeightEntry::tile_bos`). On first use, a `host_only` BO is allocated, populated, and synced once. All subsequent tokens reuse the BO with zero DMA cost.

The measured gain was only +3% (280 µs is 24% of dispatch time, but kernel compute at 733 µs / 63% dominates). However, it also eliminated ~112 MB of pre-allocated buffer memory and simplified the dispatch path. Kept for cleanliness.

---

## Why N-outer, M-inner tile loop?

The original tile loop was M-outer, N-inner. Changing to N-outer, M-inner gave a 15–28% prefill throughput improvement (measured in Phase 3). The reason: weight matrix rows (the N dimension in the output) are stored contiguously in memory. Iterating N in the outer loop keeps the weight tile access pattern sequential, reducing cache misses as we walk through the full K dimension for each N strip.

---

## Why four xclbin slots instead of one?

LLaMA-3.1-8B has four distinct K dimensions in its weight matrices:
- K=2048: attention Q/K/V/O projections
- K=4096: mixed-width layers
- K=5632: FFN down projections
- K=14336: FFN gate and up projections

A single xclbin compiled for K=2048 would miss ~65% of the compute. Multi-slot dispatch lets the backend cover all major K values, routing each matmul to the correct pre-compiled kernel. Matmuls with unlisted K values (like variable-length attention score matmuls) fall back to CPU automatically — this is by design, not a bug.

---

## Why can't attention score matmuls be offloaded?

The attention score matmul computes Q · Kᵀ where Kᵀ has K = current sequence length. This changes every token and grows with context length. xclbins are compiled for a specific fixed K — you can't compile for an unknown runtime value. To cover attention score matmuls you'd need either:

1. A separate xclbin for each possible sequence length (impractical — would need thousands), or
2. A variable-K kernel compiled with a loop over K tiles (different AIE programming model, not explored here)

This means attention score computation (O(n²) in sequence length) always runs on CPU, which is why NPU throughput degrades faster than Vulkan at long context.

---

## Why TILE_N=256 with 4 AIE columns?

The original 1-column design used TILE_N=64 — the N output tile processed per NPU call. Moving to 4 columns (Phase 6) allows TILE_N=256: each of the 4 columns independently computes a 64-wide output strip and they run in parallel.

The TILE_N increase is significant because it reduces the number of NPU dispatch calls per matmul — a 256-wide output strip covers 4× the work per xclbin invocation vs TILE_N=64. This gives +35–51% prefill throughput without changing the kernel arithmetic intensity.

The `--n-aie-cols 4` flag to `whole_array.py` controls this. The companion parameters `m=64 k=64 n=64` are the per-AIE-core tile sizes (unchanged); TILE_N scales with n-aie-cols as `TILE_N = n * n_aie_cols`.

---

## Why larger TILE_M doesn't help (Phase 11)

Phase 11 tested TILE_M=4096 and TILE_M=14336 xclbins to reduce dispatch count. With M=14336, a single FFN gate_proj matmul requires just 2 dispatches instead of 14. Expected: 30–35% throughput gain.

**Actual: zero effect.** All configurations produced ~4.5–4.7 t/s. The AIE kernel tiles M internally across 4 rows of cores regardless of host-side tile size. Total MACs (M × K × N) are identical whether you dispatch 1 large tile or 7 small ones. The NPU is compute-bound at 0.6% AIE utilisation, not dispatch-bound.

This was the key Phase 11 discovery — it disproved the Phase 9 projection that pre-staging + dispatch reduction could reach ~15 t/s. That projection assumed per-dispatch overhead was the bottleneck. In reality, kernel compute (733 µs, 63% of dispatch time) dominates everything else.

---

## Why not upstream this to llama.cpp?

The upstream llama.cpp project has an explicit AI Usage Policy in their `CONTRIBUTING.md` stating:

> "We do not accept contributions that are predominantly AI-generated without substantial human review, testing, and validation."

This backend was designed and implemented with extensive AI assistance (Claude Sonnet 4.6 and Claude Opus 4.6). While the human author validated correctness and performance, the implementation effort was predominantly AI-driven. Submitting it upstream would violate their stated policy.

The fork model is therefore correct: this lives as a separate maintained fork. Upstream llama.cpp improvements can be periodically merged in (the `upstream` remote tracks `ggml-org/llama.cpp`).

---

## Why `GGML_BACKEND_DL=ON`?

Backend dynamic loading means `libggml-xdna.so` is a separate shared object loaded at runtime rather than compiled into the binary. Benefits:

- You can switch backends by pointing `GGML_BACKEND_PATH` to a different `.so` without rebuilding
- The binary ships once; backends can be updated independently
- Both Vulkan and XDNA backends can coexist; the ggml scheduler picks between them per-op

The tradeoff is that both `.so` files in the same directory are auto-loaded. For benchmark isolation you must rename files — which is what `bench-power.sh` and `bench-context.sh` do.

---

## Weight cache dimension safety

The weight cache is keyed by tensor pointer. This is correct because model weight pointers are stable across forward passes — the same matrix always lives at the same address.

However, a subtle OOB bug existed in the original implementation: `WeightEntry` stored only the quantised data (`quant[M*K]`) and scales, with no record of the M and K values used at quantisation time. If the same pointer were ever seen with different dimensions (e.g. during model reload or in future multi-model scenarios), the cached buffer would be used with the wrong shape, causing an out-of-bounds read at `qa + (m0 + mi) * K`.

The fix adds `cached_m` and `cached_k` to `WeightEntry`. On each cache hit, the stored dimensions are compared against the current call's M and K. A mismatch erases the entry and triggers re-quantisation. In normal single-model inference the stale path is never hit — but it's now safe if it ever is.

> **LoRA caveat (Phase 10 audit):** If LoRA adapters modify weight tensors in-place without changing the pointer, the cache could serve stale quantised weights. The current backend does not support LoRA, so this is documented as a known limitation rather than a bug.

---

## Why speculative decoding doesn't help (Phase 8)

Speculative decoding batches multiple draft tokens through the target model in a single verification pass. Theoretically this should help — 44% acceptance rate with a 212 t/s Llama-3.2-1B draft model should yield measurable speedup.

It didn't. The verification step is a prefill operation on the target model, processing `n_draft + 1` tokens as a batch. But this batch still reads the full KV cache from LPDDR5. The bandwidth demand per verification step is structurally the same as sequential single-token decoding spread across more tokens. When the bottleneck is memory bandwidth, not compute, batching doesn't help.

This is the cleanest confirmation that 43.7 t/s is a hardware ceiling, not a software one.

---

## What we tried that didn't work

### `llama-cli` for benchmarking

`llama-cli` writes its timing stats to `/dev/tty` directly, not to stdout or stderr. Shell `$()` capture misses the timing line entirely — you get empty output. Switched to `llama-bench` which writes a parseable markdown table to stdout.

### `env -u GGML_BACKEND_PATH` for Vulkan isolation

Unsetting `GGML_BACKEND_PATH` disables the explicit backend load path — but it doesn't prevent `GGML_BACKEND_DL` from auto-scanning the binary directory. `libggml-vulkan.so` would still be found and loaded. Physical `.so` renaming is required.

### `-c` flag in llama-bench

`llama-bench` has no `-c` flag (context size). Passing it causes silent exit with no output (stderr was redirected to `/dev/null` in the bench scripts). Removed; llama-bench auto-sizes context from prompt + generation tokens.

### `-n 0` (no decode tokens) in bench-context.sh

With `-n 0`, llama-bench emits no output rows at all — it skips the `tg` row and apparently the `pp` row too. Fixed with `-n 1` to generate exactly one decode token.

### Empty `GGML_BACKEND_PATH` string

Setting `GGML_BACKEND_PATH=""` does not disable backend auto-discovery. An empty string tells XRT to look in the default path, not to disable loading. Backend isolation requires physical file renaming.

### ubatch size 2048 for NPU

Intuition was: larger ubatch → NPU tiles are better utilised (M fills up more). Reality: larger ubatch also means larger attention score matmuls on CPU (O(n²)), which take proportionally longer. Net effect is negative. Default ub=512 is optimal for this config.

### `--alloc-scheme=basic-sequential` crashes K=2048 with 4 columns

When building 4-column xclbins, using `--alloc-scheme=basic-sequential` aborts on K=2048 with:

```
Assertion 'targetModel.hasProperty(AIETargetModel::IsNPU)' failed (AIETargetCDODirect.cpp:149)
```

The K=4096/5632/14336 4-col builds succeed with `basic-sequential`. The K=2048 4-col build requires `--alloc-scheme=basic` instead. Root cause is not fully understood — likely the smaller K means fewer tiles and the sequential allocator hits an edge case in the CDO generator.

### `aiecc --aie-generate-npu-insts` silently skips output for 4-col builds

The `--aie-generate-npu-insts --npu-insts-name=<file>` flags to `aiecc` silently produce no output file for 4-column designs, even when "Compilation completed successfully" is printed and the xclbin is generated correctly. The xclbin itself is valid.

The fix is to extract NPU instructions manually from the `.mlir.prj/input_with_addresses.mlir` that `aiecc` leaves behind:

```bash
source /path/to/mlir-aie-env/bin/activate

aie-opt \
    --aie-assign-runtime-sequence-bd-ids \
    --aie-dma-to-npu \
    build/aie_MxKxN.mlir.prj/input_with_addresses.mlir \
    > /tmp/lowered.mlir

aie-translate --aie-npu-to-binary -o insts.txt /tmp/lowered.mlir
```

This correctly produces the NPU instruction sequence. Note: `aie-opt` must be run with absolute input paths (shell variable expansion is unreliable when piping into `aie-translate` in the same command); split into two steps as shown.

### bo_b sync deduplication (Phase 11)

Hypothesis: the same activation BO is synced once per dispatch, but multiple M-tile dispatches for the same N-tile share the same activation data. Deduplicating syncs (sync once per N-tile batch instead of per dispatch) should save ~6 × 134 µs per 7-tile batch.

Result: no measurable effect. The bo_b sync cost (134 µs, 12% of dispatch time) is dwarfed by kernel compute (733 µs, 63%). Even eliminating it entirely wouldn't change throughput meaningfully.

### Larger TILE_M xclbins (Phase 11)

Built M=4096 and M=14336 xclbins to reduce dispatch count by 2× and 7× respectively. Zero throughput change — the NPU is compute-bound, not dispatch-bound. See "Why larger TILE_M doesn't help" above.

---

## Why 128×128×16 micro-tiles (Phase 12)

Phase 12 swept 7 AIE micro-tile configurations for the decode path. The default 64×64×16 tiles use only 33% of each core's 64 KB SRAM — leaving headroom for larger tiles.

The winning config (128×128×16) uses 86% SRAM and delivers +23% decode throughput. The mechanism is not more compute per tile (which is what larger TILE_M attempted in Phase 11) but **fewer DMA setup instructions within the AIE array**. The NPU instruction count dropped from 2,580 to 1,292 — each DMA transfer moves more data, requiring fewer transfers total.

Crucially, only the **symmetric** doubling (both m and k) helps. Doubling m alone (128×64×16) or k alone (64×128×16) actually degraded performance by 12%, despite using more SRAM. The asymmetric configs generate longer instruction sequences due to unbalanced DMA patterns.

Bank-aware allocation (`--alloc-scheme=basic-sequential`) showed no difference vs the default allocator at this tile size.

---

## Why separate prefill and decode xclbin sets

Phase 12 introduced decode-specific xclbins (TILE_N=64, 128×128×16 micro-tiles) alongside the existing prefill xclbins (TILE_N=256, 64×64×64 micro-tiles). Rather than loading both sets simultaneously, a `npu-mode` shell toggle switches between them.

The reason: `find_slot` picks the best-fit slot by tile_n. With both sets loaded, decode slots (tile_n=64) would steal small-batch prefill dispatches (N < 256) from the 4-col prefill xclbins — the prefill xclbins only win when N ≥ 256, which is rare. This would silently degrade prefill throughput.

A toggle is simpler, explicit, and avoids any mode interference.

---

## Why Q8_0 for decode benchmarks (Phase 12)

Phase 12 used Meta-Llama-3-8B-Instruct Q8_0 instead of the Q4_K_M used in earlier phases. The NPU pipeline quantises all weights to int8 regardless of source format: Q4_K_M goes through Q4→F32→int8 (double quantisation), while Q8_0 goes through Q8→F32→int8 (near-lossless). Q8_0 isolates the NPU tile geometry effect from double-quantisation noise, giving cleaner benchmark signal.

### Asymmetric micro-tile configs that didn't work (Phase 12)

| Config | Micro-tile | SRAM | Avg GFLOPS | vs Baseline |
|--------|-----------|------|------------|-------------|
| A | 128×64×16 | 58% | 1,315 | −12% |
| B | 64×128×16 | 49% | 1,320 | −12% |
| D | 64×256×16 | 80% | 1,308 | −13% |
| E | 32×512×16 | 86% | 1,438 | −4% |

The pattern: increasing only one dimension (m or k) while keeping the other small creates unbalanced DMA transfer patterns that generate more instructions, not fewer. The sweet spot is symmetric growth in both m and k until SRAM is ~85% full.

### opt_perf=1 is a no-op with Peano/clang (Phase 12)

The mlir-aie build system's `OPT_PERF_ENABLED` flag maps to `AIE_LOOP_FLATTEN` → `chess_flatten_loop`. Under the open-source Peano/clang compiler (`__AIECC__`), this macro is defined as empty. The Chess compiler that supports the pragma is proprietary (requires commercial Vitis license). This means no compiler-level loop optimisation is available without AMD's proprietary toolchain.
