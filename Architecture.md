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

---

## Tiling

The NPU xclbin is compiled for a specific fixed tile size: `TILE_M × TILE_K × TILE_N`. For most slots this is `2048 × K × 64`.

Large matrices are tiled at the host level:

```
for n_tile in range(0, N, TILE_N):        # outer loop
  for m_tile in range(0, M, TILE_M):      # inner loop
    for k_tile in range(0, K, TILE_K):
      dispatch_npu(A[m_tile, k_tile], B[k_tile, n_tile], C[m_tile, n_tile])
```

The N-outer, M-inner loop ordering (introduced in phase 3) gives better spatial locality for row-major weight access and improved throughput over the original M-outer order.

**Edge tiles** (where M or N doesn't divide evenly into tile size) are zero-padded to the tile boundary on input and the padding is masked on output.

---

## Multi-Slot Dispatch

The backend supports up to 4 independently loaded xclbin slots. Each slot is compiled for a specific K dimension. At dispatch time:

1. The backend checks the K dimension of the current `MUL_MAT` operation.
2. It selects the slot whose `TILE_K` matches.
3. If no slot matches (e.g. K=seq_len for attention score matmuls), the operation falls back to CPU.

This is why attention score matmuls always run on CPU — their K dimension equals the current sequence length (variable per token), which won't match any pre-compiled fixed-K xclbin.

---

## XRT Buffer Management

Each slot maintains a pair of pre-allocated XRT DMA buffers:

- **Input buffer**: holds the quantised A (activations) and B (weights) tile
- **Output buffer**: receives the int32 accumulation result

Buffers are allocated once at init and reused across all dispatch calls (no per-dispatch malloc). This requires unlimited memlock (`ulimit -l unlimited`) because XRT pins these pages in physical memory for DMA.

The dispatch sequence per tile:
1. Copy quantised tile data into XRT input buffer (`xclSyncBO` host→device)
2. Enqueue kernel run
3. Wait for completion (`run.wait()` with configurable timeout)
4. Copy result from output buffer (`xclSyncBO` device→host)
5. Dequantise result into the ggml output tensor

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
