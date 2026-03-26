# Performance

All measurements: **Meta-Llama-3.1-8B-Instruct Q4_K_M**, Ryzen AI MAX 385, CachyOS Linux 6.19.6.

Tools: `llama-bench -r 1 --no-warmup`, `tools/bench-context.sh`, `tools/bench-power.sh`.

---

## Prefill throughput vs context length

| Backend | pp=512 | pp=2048 | pp=4096 | pp=8192 | Decode |
|---------|--------|---------|---------|---------|--------|
| CPU only | 4.6 t/s | 4.3 t/s | 4.0 t/s | 3.6 t/s | ~4.4 t/s |
| NPU 1-col (Phase 5, ub=512) | 10.2 t/s | 12.9 t/s | 11.7 t/s | 8.9 t/s | ~4.1 t/s |
| **NPU 4-col (Phase 6, ub=512)** | **13.7 t/s** | **19.5 t/s** | **16.2 t/s** | **10.9 t/s** | ~4.1 t/s |
| Vulkan iGPU (KHR_coopmat, ngl=99) | 833 t/s | 783 t/s | 696 t/s | 609 t/s | ~43 t/s |

### What the numbers mean

- **Phase 6 (4-col, TILE_N=256)** uses all 4 AIE columns in parallel: +35–51% prefill over Phase 5.
- **NPU is 3–5× faster than CPU** at all context lengths. Peak efficiency at pp=2048 — exactly one full XDNA2 tile (M=2048, TILE_N=256).
- **NPU degrades at longer context** because attention score matmuls have K=seq_len (variable), which doesn't match any compiled xclbin. Those fall to CPU. At pp=8192, O(n²) CPU attention matmuls dominate runtime.
- **Vulkan degrades ~27%** from pp=512 to pp=8192 (bandwidth-limited at long sequence). NPU 4-col degrades ~21% over the same range — more context-resilient in relative terms.
- **ub=2048 does not help NPU**: larger CPU-side attention batches (O(n²)) cost more than the benefit from better tile fill. Default ub=512 is optimal.
- **8k context is viable**: KV cache ≈ 1 GiB + model ≈ 4.6 GiB → 30 GiB system RAM is sufficient.

---

## Power and energy efficiency

Measured via `tools/bench-power.sh` (pp=160, tg=30, hwmon3/power1_input sampled at 200ms intervals):

| Backend | Prefill | Decode | Avg SoC power | Energy per token |
|---------|---------|--------|--------------|-----------------|
| NPU 1-col (Phase 5) | ~12 t/s | 4.1 t/s | 45.8 W | **11.2 J/tok** |
| **NPU 4-col (Phase 6)** | 32.7 t/s | 3.6 t/s | 58.5 W | **16.2 J/tok** |
| Vulkan | 632 t/s | 41.6 t/s | 52.2 W | **1.3 J/tok** |

### Key takeaways

**Vulkan is 12× more energy-efficient per token.** Decode speed dominates J/tok — Vulkan is 11× faster on decode and only draws slightly more power.

**4-col NPU uses more power than 1-col.** All 4 AIE columns are active even during decode, raising idle NPU power from ~46 W to ~59 W. Since decode doesn't use the NPU (M=1, no xclbin covers single-token), the extra power gives no decode benefit — J/tok increases from 11.2 to 16.2.

**NPU's real advantage is workload isolation.** It runs on dedicated XDNA2 silicon with no overlap with the Radeon iGPU. When the iGPU is under load (gaming, rendering, Vulkan compute), the NPU continues inference without contention. The Vulkan backend competes for the same iGPU that other workloads use.

---

## When to use NPU vs Vulkan

**Use Vulkan when:**
- The iGPU is idle
- You want maximum throughput (40–200× faster prefill, 10× faster decode)
- You're benchmarking or doing one-shot inference

**Use NPU when:**
- The iGPU is busy: gaming, rendering, Stable Diffusion, Vulkan compute
- Running inference in the background alongside GPU workloads
- Thermal/noise matters — 22W less SoC power keeps fans quieter
- You need predictable, uncontended inference latency

---

## Layer coverage by K dimension

For LLaMA-3.1-8B, the matmuls that each slot covers:

| Slot | K value | Layers covered | Proportion of compute |
|------|---------|----------------|----------------------|
| 1 | 2048 | Attention Q, K, V, O projections (all 32 layers) | ~25% |
| 2 | 4096 | Mixed attention (varies by model) | ~10% |
| 3 | 5632 | FFN down projections (all 32 layers) | ~20% |
| 4 | 14336 | FFN gate and up projections (all 32 layers) | ~45% |

Attention score matmuls (K=seq_len, variable per token) always fall to CPU — these are O(n²) in sequence length and are the bottleneck at long context.
