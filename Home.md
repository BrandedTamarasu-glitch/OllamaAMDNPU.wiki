# OllamaAMDNPU Wiki

**llama.cpp fork with a custom AMD XDNA2 NPU backend for Ryzen AI MAX processors.**

This fork offloads `GGML_OP_MUL_MAT` (the dominant operation in LLM inference) to the dedicated XDNA2 NPU silicon found in Ryzen AI MAX (Strix Halo) processors using AMD's XRT runtime. All other operations fall back to the CPU backend automatically.

---

## Pages

| Page | Description |
|------|-------------|
| [Setup Guide](Setup-Guide) | Hardware requirements, building xclbins, building llama.cpp |
| [Running Inference](Running-Inference) | Environment variables, launching inference, expected output |
| [Performance](Performance) | Benchmark results across context lengths and power measurements |
| [Architecture](Architecture) | How the backend works: XRT dispatch, tiling, weight cache, slot system |
| [Design Decisions](Design-Decisions) | Why we made the choices we did and what we learned |
| [Troubleshooting](Troubleshooting) | Common issues, error messages, and fixes |

---

## Quick Summary

| Metric | Value |
|--------|-------|
| Hardware | AMD Ryzen AI MAX 385 (XDNA2 / npu5) |
| Best prefill | 530 t/s pp512 (Vulkan iGPU) |
| Best decode | 44.09 t/s (Vulkan iGPU) |
| NPU prefill (4-col) | 4.71 t/s pp512 (Phase 10) · **17.70 t/s pp160 (Phase 17B, tile_n=128) — beats Vulkan** |
| NPU decode (Phase 12, 128×128×16 tiles) | 1.40 t/s (+23% vs Phase 11) |
| Vulkan power | 52.2 W avg, 1.3 J/tok decode |
| Decode ceiling | 43.7 t/s — LPDDR5 bandwidth limit (Phase 8 confirmed) |
| NPU AIE utilisation | 0.6% of theoretical peak (Phase 11) |
| Models tested | Meta-Llama-3.1-8B-Instruct Q4_K_M |
| Max context tested | 8,192 tokens (30 GiB RAM sufficient) |

**Recommended config:** Use **Vulkan** for most workloads (530 t/s prefill at pp=512, 44 t/s decode). **Phase 17B update:** NPU-only prefill now beats Vulkan at small context (17.70 t/s vs 16.41 t/s at pp=160). Use the Phase 17B 8-slot env for short-context prefill workloads; crossover vs Vulkan at longer pp TBD in Phase 17C.

**Use NPU when:** The iGPU is busy (gaming, rendering, GPU compute) — NPU runs on dedicated XDNA2 silicon with no GPU contention. Or for short-context inference (pp≤160) where NPU prefill is now faster than Vulkan.

> **Phase 9 correction:** Earlier wiki versions claimed 43.7 t/s "NPU decode" in Phase 7. This was Vulkan decode (`llama-bench` defaults to `ngl=99`). Actual NPU decode is ~0.7 t/s. See [Phase 9 changelog](https://brandedtamarasu-glitch.github.io/OllamaAMDNPU/xdna-npu/phase9.html).

---

## Repository Layout

```
ggml/src/ggml-xdna/        ← XDNA2 NPU backend (all new code)
  ggml-xdna.cpp            ← backend implementation
  ggml-xdna.h              ← public header
tools/
  bench-power.sh           ← SoC power measurement (NPU vs Vulkan)
  bench-context.sh         ← prefill throughput across context lengths
  setup-check.sh           ← preflight environment validation
  env-template.sh          ← environment variable template
docs/xdna-npu/             ← phase-by-phase changelog (HTML)
```

Everything else is upstream [llama.cpp](https://github.com/ggml-org/llama.cpp).

---

## Project Status (Phase 17B)

**Phase 17B milestone: NPU prefill now beats Vulkan at small context.** At pp=160, NPU-only prefill reaches 17.70 t/s (±1.98 std dev) vs Vulkan's 16.41 t/s — a +7.8% advantage. This is the first phase where the NPU backend outperforms Vulkan on any real-world metric.

The result was achieved by increasing the prefill tile from N=64 to N=128 (inner tiles m=32 k=128 n=32, constrained by M=128 with 4 AIE rows/cols), eliminating the dispatch overhead that made tile_n=64 net-negative compared to Vulkan.

Phase 17C will characterise the NPU vs Vulkan crossover point across pp=32–512 and explore tile_n=256 for further prefill gains.

For decode, Phase 12's 128×128×16 micro-tile result (1.40 t/s, +23% vs baseline) remains the current best. Vulkan decode (44 t/s) is still far ahead — NPU decode is not competitive.

---

## AI Assistance

This project was designed and implemented with the assistance of **Claude Sonnet 4.6** and **Claude Opus 4.6** by [Anthropic](https://www.anthropic.com), accessed via [Claude Code](https://claude.ai/code). AI assistance covered backend architecture, XRT dispatch design, tile loop optimisation, performance debugging, xclbin build experimentation, benchmarking tooling, and documentation.
