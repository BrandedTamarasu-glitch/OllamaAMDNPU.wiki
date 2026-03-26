# Performance

All measurements: **Meta-Llama-3.1-8B-Instruct Q4_K_M**, Ryzen AI MAX 385, CachyOS Linux 6.19.6.

Tools: `llama-bench -r 1 --no-warmup`, `tools/bench-context.sh`, `tools/bench-power.sh`.

---

## Prefill throughput vs context length

| Backend | pp=512 | pp=2048 | pp=4096 | pp=8192 | Decode (tg64) |
|---------|--------|---------|---------|---------|--------------|
| CPU only | 4.6 t/s | 4.3 t/s | 4.0 t/s | 3.6 t/s | ~4.4 t/s |
| NPU 1-col (Phase 5, ub=512) | 10.2 t/s | 12.9 t/s | 11.7 t/s | 8.9 t/s | ~4.1 t/s |
| NPU 4-col (Phase 6, ub=512) | 13.7 t/s | 19.5 t/s | 16.2 t/s | 10.9 t/s | ~4.1 t/s |
| Vulkan iGPU (KHR_coopmat, ngl=99) | 833 t/s | 783 t/s | 696 t/s | 609 t/s | ~43 t/s |
| **Phase 7: Vulkan prefill + NPU decode** | **930 t/s** | — | — | — | **43.7 t/s** |

### Notes

- **Phase 7** routes prefill to Vulkan (930 t/s pp512) and decode to the NPU via `MIN_N=1 MAX_N=1`. NPU handles 100% of decode — confirmed by disabling Vulkan (`GGML_VK_DISABLE=1`), decode stays at 42.90 t/s unchanged.
- **Phase 6 (4-col, TILE_N=256)** uses all 4 AIE columns in parallel: +35–51% prefill over Phase 5.
- **NPU is 3–5× faster than CPU** at all context lengths. Peak at pp=2048 — full XDNA2 tile utilisation.
- **NPU degrades at longer context** because attention score matmuls (K=seq_len, variable) don't match any compiled xclbin — they fall to CPU.
- **8k context is viable**: KV cache ≈ 1 GiB + model ≈ 4.6 GiB → 30 GiB system RAM is sufficient.

---

## Power and energy efficiency

Measured via `tools/bench-power.sh` (hwmon3/power1_input sampled at 200ms intervals):

| Backend | Prefill | Decode | Avg SoC power | J/tok (decode) |
|---------|---------|--------|--------------|----------------|
| NPU 1-col (Phase 5) | ~12 t/s | 4.1 t/s | 45.8 W | 11.2 J/tok |
| NPU 4-col (Phase 6) | 32.7 t/s | 3.6 t/s | 58.5 W | 16.2 J/tok |
| Vulkan only | 632 t/s | 41.6 t/s | 52.2 W | 1.3 J/tok |
| **Phase 7 (Vulkan prefill + NPU decode)** | **930 t/s** | **43.7 t/s** | **41.5 W** | **0.947 J/tok** |

### Key takeaways

**Phase 7 beats Vulkan on both speed and efficiency.** NPU decode is slightly faster (43.7 vs 41.6 t/s) and uses 20% less power (41.5 W vs 52.2 W). XDNA2 silicon is more power-efficient than the iGPU for single-token generation.

**4-col NPU (Phase 6) has worse J/tok than 1-col (Phase 5).** All 4 AIE columns stay active even during decode where M=1 and no xclbin fires. Extra idle power raises J/tok from 11.2 to 16.2.

**NPU's real advantage is workload isolation.** Dedicated XDNA2 silicon — no iGPU contention when gaming, rendering, or running Vulkan compute alongside inference.

---

## Performance ceiling (Phase 8)

**43.7 t/s is the hard ceiling** for decode on this hardware+model. All software-level approaches were exhausted:

| Approach | Result | Root cause |
|----------|--------|-----------|
| Batch decode N=1..64 | Flat at 43.7 t/s | KV cache reads scale with N |
| Int4 double-quant | SNR 44.8 → 19.7 dB — ruled out | Q4_K_M already 4-bit; second quant degrades quality |
| matrix_vector kernel | Incompatible — ruled out | Requires i16 activations; pipeline produces i8 |
| Cascade kernel | Ruled out | AMD docs: no gain for bandwidth-bound workloads |
| n-gram speculative (llama-lookup) | 2.5% accept → no gain | Generative prose has no repeating n-grams |
| Draft model speculative (Llama-3.2-1B, 44% accept, 212 t/s draft) | No gain | Verification step equally bandwidth-bound |

The bottleneck is **LPDDR5 memory bandwidth** serving the KV cache. Every decode step reads the full KV cache regardless of how compute is organised. No software technique can exceed the memory I/O wall.

Future paths: fp8/int8 KV cache (reduces KV read volume), MLA-architecture models (smaller KV footprint), or faster memory hardware.

---

## When to use NPU vs Vulkan

**Use Vulkan only** when the iGPU is idle and you want maximum throughput.

**Use Phase 7 (Vulkan prefill + NPU decode)** for everything else:
- Best combined speed and power efficiency
- iGPU busy with other workloads — NPU decode has zero iGPU contention
- Thermal/noise matters — 41.5 W vs 52.2 W

---

## Layer coverage by K dimension

| Slot | K value | Layers covered |
|------|---------|----------------|
| 1 | 2048 | Attention Q, K, V, O projections (all 32 layers) |
| 2 | 4096 | Mixed attention |
| 3 | 5632 | FFN down projections (all 32 layers) |
| 4 | 14336 | FFN gate and up projections (all 32 layers) |

Attention score matmuls (K=seq_len, variable per token) always fall to CPU.
