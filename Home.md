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
| NPU vs CPU | 2–3× faster prefill at all context lengths |
| NPU vs Vulkan | Vulkan is 40–200× faster but uses the iGPU |
| NPU power advantage | ~22 W less SoC power than Vulkan, lower fan noise |
| Models tested | Meta-Llama-3.1-8B-Instruct Q4_K_M |
| Max context tested | 8,192 tokens (30 GiB RAM sufficient) |

**When to use NPU:** the iGPU is busy (gaming/rendering/GPU compute), or thermal/noise matters.
**When to use Vulkan:** maximum throughput and the GPU is idle.

---

## Repository Layout

```
ggml/src/ggml-xdna/        ← XDNA2 NPU backend (all new code)
  ggml-xdna.cpp            ← backend implementation
  ggml-xdna.h              ← public header
tools/
  bench-power.sh           ← SoC power measurement (NPU vs Vulkan)
  bench-context.sh         ← prefill throughput across context lengths
```

Everything else is upstream [llama.cpp](https://github.com/ggml-org/llama.cpp).

---

## AI Assistance

This project was designed and implemented with the assistance of **Claude Sonnet 4.6** (`claude-sonnet-4-6`) by [Anthropic](https://www.anthropic.com), accessed via [Claude Code](https://claude.ai/code). AI assistance covered backend architecture, XRT dispatch design, tile loop optimisation, performance debugging, benchmarking tooling, and documentation.
