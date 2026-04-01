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
| **Vulkan (Phase 7, ngl=99)** | **930 t/s** | — | — | — | **44 t/s** |
| NPU 4-col (Phase 9 restored) | 12.2 t/s | 18.4 t/s | — | — | 0.65 t/s |
| **NPU 4-col + Phase 10 bo_a cache** | **4.71 t/s** ¹ | — | — | — | **~0.7 t/s** |
| **NPU decode (Phase 12, 128×128×16)** | — | — | — | — | **1.40 t/s** ² |
| CPU only (pp=160 baseline) | 17.12 t/s | — | — | — | — |
| **NPU prefill (Phase 17B, tile_n=128)** | **17.70 t/s** ³ | — | — | — | — |

### Notes

- ¹ **Phase 10 NPU-only measurement** (Vulkan hidden, `MIN_N=2`, `ngl=0`). The lower pp512 number vs Phase 6/9 reflects pure NPU isolation — earlier measurements included mixed CPU/NPU scheduling effects.
- ² **Phase 12 decode measurement**: Meta-Llama-3-8B-Instruct Q8_0, NPU-only (`GGML_VK_DISABLE=1`), ngl=0, 32 tokens, 3 reps. Uses optimised 128×128×16 micro-tiles (vs baseline 64×64×16). +23% improvement from halving the NPU instruction sequence length.
- ³ **Phase 17B prefill measurement**: pp=160 (not pp=512 — see column header), Meta-Llama-3-8B-Instruct Q8_0, NPU-only (Vulkan SO hidden + `GGML_VK_VISIBLE_DEVICES=""`), 8-slot env (tile_n=128 prefill slots 1–4, tile_n=64 decode slots 5–8), -r 3, std dev ±1.98 t/s. Matches CPU-only prefill (17.12 t/s) — NPU viability confirmed for iGPU-busy scenarios. See Phase 17C section below for full pp sweep.
- **Phase 9 correction:** Phase 7 originally claimed 43.84 t/s "NPU decode". This was Vulkan decode — `llama-bench` defaults to `ngl=99`, routing all operations to the GPU. The `GGML_VK_DISABLE=1` confirmation was also invalid (that env var does not disable Vulkan in this build). See [Phase 9 changelog](https://brandedtamarasu-glitch.github.io/OllamaAMDNPU/xdna-npu/phase9.html).
- **NPU decode is 0.65–0.7 t/s** with default 64×64 micro-tiles, improving to **1.40 t/s** with Phase 12's 128×128×16 tiles. Still compute-bound at <1% AIE utilisation.
- **Phase 6 (4-col NPU, TILE_N=256)** uses all 4 AIE columns in parallel: +35–51% prefill over Phase 5.
- **NPU degrades at longer context** because attention score matmuls (K=seq_len, variable) don't match any compiled xclbin — they fall to CPU.
- **8k context is viable**: KV cache ≈ 1 GiB + model ≈ 4.6 GiB → 30 GiB system RAM is sufficient.

---

## Phase 17C: NPU prefill pp sweep (tile_n=128)

NPU sweep with XDNA only (Vulkan SO hidden, `GGML_VK_VISIBLE_DEVICES=""`, -r 5, separate invocation per pp):

| pp | NPU t/s (±std dev) | CPU t/s | NPU vs CPU |
|---|---|---|---|
| 32  | 3.20 ± 0.36  | 17.12 | −81.3% |
| 64  | 6.14 ± 0.58  | 17.12 | −64.1% |
| 128 | 21.58 ± 3.19 | 17.12 | **+26.0%** |
| 256 | **24.48 ± 0.95** | 17.12 | **+43.0%** |
| 512 | 23.35 ± 0.55 | 17.12 | **+36.4%** |

CPU baseline: pp=160 measurement, assumed flat across this range (memory-bandwidth-bound).

**NPU exceeds CPU at pp≥128.** Crossover estimated at ~pp90–100 (steep jump between pp64 and pp128 suggests slot-routing transition at N≥128 tiles). Peak: **24.48 t/s at pp=256**.

Vulkan reference (clean env, -r 5):

| pp | Vulkan t/s (±std dev) |
|---|---|
| 32  | 356.22 ± 0.47  |
| 64  | 615.15 ± 0.94  |
| 128 | 790.09 ± 0.84  |
| 256 | 888.46 ± 1.26  |
| 512 | 811.13 ± 1.76  |

Vulkan is 35–111× faster — not the comparison target. NPU goal is CPU parity on dedicated silicon when the iGPU is busy.

> **OOM note:** `llama-bench -p 32,64,128,256,512` with XDNA backend triggers OOM kill (exit 137) after pp=64. XRT context does not release resources between test iterations within one process. Workaround: separate invocation per pp value.

---

## Power and energy efficiency

Measured via `tools/bench-power.sh` (hwmon auto-detected, sampled at 200ms intervals):

| Backend | Prefill | Decode | Avg SoC power | J/tok (decode) |
|---------|---------|--------|--------------|----------------|
| NPU 1-col (Phase 5) | ~12 t/s | 4.1 t/s | 45.8 W | 11.2 J/tok |
| NPU 4-col (Phase 6) | 32.7 t/s | 3.6 t/s | 58.5 W | 16.2 J/tok |
| Vulkan only | 632 t/s | 41.6 t/s | 52.2 W | 1.3 J/tok |
| Vulkan (Phase 7) | 930 t/s | 44 t/s | 41.5 W | 0.947 J/tok |

### Key takeaways

**Vulkan is the best option for most workloads** — 530 t/s prefill (pp=512), 44 t/s decode, lowest J/tok at 0.947 (Phase 7 measurement).

**Phase 17B: NPU prefill achieves CPU parity at small context.** At pp=160, NPU-only prefill reaches 17.70 t/s — matching CPU-only (17.12 t/s). This confirms NPU viability as a prefill backend when the iGPU is busy. Vulkan remains ~790 t/s at pp=128; NPU does not compete with Vulkan and is not intended to.

**NPU's real advantage is workload isolation.** Dedicated XDNA2 silicon — no iGPU contention when gaming, rendering, or running Vulkan compute alongside inference.

---

## Vulkan decode ceiling (Phase 8)

**43.7 t/s is the hard ceiling** for Vulkan decode on this hardware+model. All software-level approaches were exhausted:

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

## NPU compute ceiling (Phase 10–12)

**All host-side NPU optimisations are exhausted.** The bottleneck is AIE kernel compute, not dispatch overhead.

The int8 matmul kernel achieves **2.93 GOPS** on a theoretical peak of **480 GOPS** (4 cols × 5 cores × 16 int8 lanes × 1.5 GHz) = **0.6% AIE utilisation**.

| Approach | Expected gain | Actual result |
|----------|---------------|---------------|
| Phase 10: bo_a DMA elimination (weight pre-staging) | −24% dispatch time | +3% prefill, 112 MB memory saved |
| bo_b sync deduplication | −12% dispatch time | No measurable effect |
| TILE_M=4096 xclbins (halve dispatches) | +20–30% | No change (4.56 t/s) |
| TILE_M=14336 xclbins (7× fewer dispatches) | +30–35% | No change (4.60 t/s) |
| xrt::runlist batch dispatch | <1% theoretical | Researched, not tested (compute-bound) |
| **Phase 12: micro-tile 128×128×16** | **Reduce AIE instruction count** | **+23% decode (1.14 → 1.40 t/s)** |

Reducing host-side dispatch count by 7× had zero effect — total MACs are identical. But Phase 12 showed that **AIE-side micro-tile geometry** is a productive axis: doubling both m and k from 64 to 128 halved the NPU instruction sequence (1,292 vs 2,580 instructions) while staying within the 64 KB SRAM budget at 86% utilisation.

### Micro-tile sweep results (Phase 12)

7 configurations tested on standalone `whole_array.exe` (M=2048, K=4096, N=64, 4-col):

| Micro-tile (m×k×n) | SRAM | Avg GFLOPS | vs Baseline |
|---------------------|------|------------|-------------|
| 64×64×16 (baseline) | 33% | 1,495 | — |
| 128×64×16 | 58% | 1,315 | −12% |
| 64×128×16 | 49% | 1,320 | −12% |
| **128×128×16** | **86%** | **1,833** | **+23%** |
| 64×256×16 | 80% | 1,308 | −13% |
| 32×512×16 | 86% | 1,438 | −4% |
| 128×128×16 (bank-aware) | 86% | 1,835 | +23% |

Key insight: the dominant factor is NPU instruction count (DMA setup overhead within the AIE array), not compute-per-byte ratio. Only the symmetric doubling (m=128, k=128) reduces instructions; asymmetric configs increase them.

### What would move the needle

Further NPU improvement requires **kernel-level changes in mlir-aie**:
- Vectorised int8 MAC (fully utilise 16-wide SIMD lanes)
- DMA/compute overlap (deeper FIFO pipelines to hide DMA latency)
- Proprietary Chess compiler access (`opt_perf=1` is a no-op under Peano/clang — `AIE_LOOP_FLATTEN` compiles to empty)
- Dedicated LLaMA-optimised int8 kernel (vs general-purpose `whole_array`)
- AMD official Ryzen AI SDK kernels (not currently compatible with XRT dispatch model)

---

## When to use NPU vs Vulkan

**Use Vulkan** for all inference workloads where the iGPU is available — it is ~46× faster for prefill and ~30× faster for decode than CPU.

**Use NPU prefill (Phase 17B/17C config) when:**
- The iGPU is busy (gaming, rendering, GPU compute) and you still want inference — NPU runs on dedicated XDNA2 silicon with zero iGPU contention
- Prompt length is **pp≥128**: NPU beats CPU by 26–43% in this range (Phase 17C: crossover ~pp90–100, peak 24.48 t/s at pp=256)
- You're experimenting with XDNA2 kernel development or NPU dispatch patterns

**NPU vs CPU** is the meaningful comparison. Phase 17C result: NPU exceeds CPU at pp≥128, below CPU at pp≤64. Vulkan is not the target.

**NPU decode** (1.40 t/s Phase 12) is slower than CPU decode — decode on CPU or Vulkan.

---

## Layer coverage by K dimension

| Slot | K value | Layers covered |
|------|---------|----------------|
| 1 | 2048 | Attention Q, K, V, O projections (all 32 layers) |
| 2 | 4096 | Mixed attention |
| 3 | 5632 | FFN down projections (all 32 layers) |
| 4 | 14336 | FFN gate and up projections (all 32 layers) |

Attention score matmuls (K=seq_len, variable per token) always fall to CPU.
