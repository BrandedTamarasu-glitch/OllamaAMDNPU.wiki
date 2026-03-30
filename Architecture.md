# Architecture

## Overview

The XDNA2 backend implements the [ggml backend interface](https://github.com/ggml-org/llama.cpp/blob/master/ggml/include/ggml-backend.h). It intercepts `GGML_OP_MUL_MAT` operations, decides whether to offload them to the NPU, and falls back to the CPU for everything else.

```
llama.cpp inference engine
        │
        ▼
  ggml graph scheduler
        │
        ├── GGML_OP_MUL_MAT ──► XDNA backend (if K matches a slot and size ≥ threshold)
        │                              │
        │                              ▼
        │                       XRT kernel dispatch
        │                        (tiled, int8)
        │
        └── all other ops ──────► CPU backend
```

---

## The ggml Backend Interface

ggml backends register themselves by implementing a set of function pointers:

- `backend_init` — allocate XRT context, load xclbin(s), allocate DMA buffers
- `backend_free` — release XRT resources
- `supports_op` — return true for `GGML_OP_MUL_MAT` when K matches a loaded slot
- `graph_compute` — execute each op; for `MUL_MAT`, run the tiled NPU dispatch loop

When `GGML_BACKEND_DL=ON` is used (as in this build), backends are compiled as shared objects (`libggml-xdna.so`) and auto-discovered at runtime. The ggml scheduler asks each backend `supports_op()` for every node in the compute graph and assigns the node to the backend that claims it.

---

## Quantisation

The NPU kernel operates on **int8** inputs with **int32** accumulation:

- **Weights** (the `src0` tensor in `MUL_MAT`): quantised to int8 with per-row scale factors on first use, then **cached**. Subsequent tokens reuse the cached quantised weights, eliminating re-quantisation overhead. The cache is keyed by the tensor pointer (stable for model weights across forward passes). If the same pointer is reused with different dimensions (unlikely in practice but possible during model reload), the stale entry is invalidated and re-quantised.
- **Activations** (the `src1` tensor): quantised per-call since they change every token.

Scale factors are stored alongside the int8 data. After NPU accumulation produces int32 output, the backend dequantises back to float32 using the per-row scales before returning to ggml.

This means **first-token latency is slightly higher** (weight quantisation + cache population), but all subsequent tokens benefit from cached weights.

> **Double quantisation note (Phase 10 audit):** Q4_K_M weights go through Q4→F32→int8. The intermediate F32 step is required because ggml's dequant functions (`dequantize_row_*`) only produce F32. Direct Q4→int8 would require custom dequant paths for each quant type. The additional quantisation error from F32→int8 is negligible at Q4 precision levels.

---

## Tiling

There are two levels of tiling in the NPU dispatch path:

### Host-level tiling (TILE_M × TILE_K × TILE_N)

The NPU xclbin is compiled for a specific fixed tile size: `TILE_M × TILE_K × TILE_N`. Prefill mode uses `2048 × K × 256` (4-column); decode mode uses `2048 × K × 64` (4-column, smaller N for single-token batches).

Large matrices are tiled at the host level:

```
for n_tile in range(0, N, TILE_N):        # outer loop
  for m_tile in range(0, M, TILE_M):      # inner loop
    for k_tile in range(0, K, TILE_K):
      dispatch_npu(A[m_tile, k_tile], B[k_tile, n_tile], C[m_tile, n_tile])
```

The N-outer, M-inner loop ordering (introduced in phase 3) gives better spatial locality for row-major weight access and improved throughput over the original M-outer order.

**Edge tiles** (where M or N doesn't divide evenly into tile size) are zero-padded to the tile boundary on input and the padding is masked on output.

> **Phase 11 finding:** Larger TILE_M values (4096, 14336) were tested to reduce dispatch count. They had no effect on throughput because the AIE kernel tiles M internally across 4 rows of cores regardless of host-side tile size. Total MACs are identical.

### AIE-level micro-tiling (m × k × n)

Within each xclbin, the `whole_array` kernel distributes work across AIE cores using micro-tiles of size `m × k × n`. Each AIE2P core has **64 KB of data memory (SRAM)** which constrains the micro-tile size:

```
SRAM budget: 2 × (m×k + k×n + m×n×4) + 3328 (stack) ≤ 65536
```

The `×4` on the C buffer accounts for int32 accumulation (4 bytes vs 1 byte for int8 A/B). Double-buffering (×2) enables ping-pong DMA overlap.

Phase 12 discovered that **micro-tile geometry has a larger impact than host-side dispatch count**. The optimal decode micro-tile is **128×128×16** (86% SRAM utilisation), which halves the NPU instruction sequence length vs the default 64×64×16 and yields +23% decode throughput. Asymmetric configurations (128×64, 64×128, 64×256) performed worse despite similar SRAM usage — the symmetric doubling produces the most compact instruction sequence.

---

## Weight Tile Pre-staging (Phase 10)

Phase 10 introduced a lazily-populated cache of pre-staged XRT buffer objects (`WeightEntry::tile_bos`). Instead of copying weight tiles into a shared `bo_a` buffer on every dispatch:

1. **Cache miss (first token):** A `host_only` BO is allocated via `group_id(3)`, populated with the quantised weight tile, and synced once.
2. **Cache hit (all subsequent tokens):** The pre-staged BO is passed directly to the kernel with zero memcpy or sync.

BOs are keyed by `(slot_idx << 32) | tile_row_index` and destroyed automatically when the weight cache entry is invalidated.

This eliminated the per-dispatch 280 µs bo_a DMA cost and saved ~112 MB of pre-allocated buffer memory (the per-slot `bo_a` was removed from `XclbinSlot`). Measured impact: +3% prefill throughput — marginal, because kernel compute (733 µs, 63% of dispatch time) dominates.

---

## Multi-Slot Dispatch

The backend supports up to 4 independently loaded xclbin slots. Each slot is compiled for a specific K dimension. At dispatch time:

1. The backend checks the K dimension of the current `MUL_MAT` operation.
2. It selects the slot whose `TILE_K` matches.
3. If no slot matches (e.g. K=seq_len for attention score matmuls), the operation falls back to CPU.

This is why attention score matmuls always run on CPU — their K dimension equals the current sequence length (variable per token), which won't match any pre-compiled fixed-K xclbin.

---

## XRT Buffer Management

Each slot maintains pre-allocated XRT DMA buffers:

- **bo_b**: holds the quantised activation tile (synced per dispatch)
- **bo_c**: receives the int32 accumulation result
- **Weight tile BOs** (Phase 10): per-tile cached `host_only` BOs for weight data

Buffers are allocated once and reused across all dispatch calls (no per-dispatch malloc). This requires unlimited memlock (`ulimit -l unlimited`) because XRT pins these pages in physical memory for DMA.

The dispatch sequence per tile:
1. Retrieve or create pre-staged weight BO (Phase 10 cache)
2. Copy quantised activation tile into bo_b and sync (`xclSyncBO` host→device)
3. Enqueue kernel run with bo_a (cached), bo_b, bo_c
4. Wait for completion (`run.wait()` with configurable timeout)
5. Copy result from bo_c (`xclSyncBO` device→host)
6. Dequantise result into the ggml output tensor

---

## Backend Loading (GGML_BACKEND_DL)

With `GGML_BACKEND_DL=ON`, llama.cpp scans the directory of the running binary for files matching `libggml-*.so` at startup and `dlopen()`s each one. Each `.so` exports a `ggml_backend_register()` entry point.

This means:
- `GGML_BACKEND_PATH` pointing to `libggml-xdna.so` loads the XDNA backend
- But `libggml-vulkan.so` in the same directory is also auto-loaded unless physically removed
- To isolate backends for benchmarking, the `.so` files must be renamed (see `bench-power.sh` and `bench-context.sh`)

---

## What Falls Back to CPU

| Operation type | Reason |
|----------------|--------|
| Attention score matmul (Q·Kᵀ) | K = seq_len (variable), no matching xclbin slot |
| Softmax, RoPE, RMS norm | Not `MUL_MAT` operations |
| Small matmuls below MIN_BATCH threshold | NPU dispatch overhead not worth it |
| Matmuls with K not matching any slot | No compiled kernel available |
| All non-MUL_MAT ops | Only MUL_MAT is dispatched to NPU |

For LLaMA-3.1-8B at pp=512, roughly 70–75% of the heavy matmul compute goes to the NPU. At pp=8192, the variable-K attention matmuls (O(n²) in sequence length) dominate and the NPU fraction shrinks.

---

## NPU Compute Bottleneck (Phase 11–12)

The AIE kernel achieves 2.93 GOPS on int8 matmul — 0.6% of the 480 GOPS theoretical peak (4 cols × 5 cores × 16 int8 lanes × 1.5 GHz). The bottleneck is inside the AIE kernel, not host-side dispatch:

| Dispatch component | Time (K=4096) | % of total |
|-------------------|---------------|------------|
| bo_a DMA (weight) | ~~280 µs~~ → 0 (Phase 10) | ~~24%~~ → 0% |
| bo_b sync (activations) | 134 µs | 12% |
| Kernel compute | 733 µs | **63%** |
| bo_c readback | 5 µs | 0.4% |

Kernel compute dominates. Reducing dispatches from 14 to 2 per matmul (via TILE_M=14336) changed nothing — total MACs are identical.

Phase 12 showed that the kernel-internal instruction sequence is a key factor: 128×128×16 micro-tiles reduce the instruction count from 2,580 to 1,292, yielding +23% decode throughput. This is the first confirmed path to improving AIE utilisation without modifying the kernel source code.
