# Running Inference

## Prerequisites

- Setup completed per [Setup Guide](Setup-Guide)
- Environment variables set in `~/.zshrc` / `~/.bashrc`
- A GGUF model file downloaded

## Basic inference

```bash
cd /path/to/OllamaAMDNPU

./build/bin/llama-cli \
  -m models/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf \
  -p "Explain the AMD XDNA2 NPU architecture in simple terms." \
  -n 256
```

Expected startup output (before the response):
```
ggml_xdna: kernel ready — tile 2048×2048×64
ggml_xdna: slot 2 ready — tile 2048×4096×64
ggml_xdna: slot 3 ready — tile 2048×5632×64
ggml_xdna: slot 4 ready — tile 2048×14336×64
llm_load_tensors: CPU_Mapped model buffer size = 4648.81 MiB
...
```

---

## Environment Variables Reference

### Required (Slot 1)

| Variable | Description |
|----------|-------------|
| `GGML_BACKEND_PATH` | Path to `libggml-xdna.so` — required for the XDNA backend to be loaded |
| `GGML_XDNA_XCLBIN_PATH` | Path to compiled `.xclbin` for slot 1 |
| `GGML_XDNA_INSTR_PATH` | Path to `_sequence.bin` instruction file for slot 1 |
| `GGML_XDNA_TILE_K` | K dimension this xclbin was compiled for (e.g. `2048`) |
| `GGML_XDNA_TILE_M` | M tile size (must match xclbin compile params, e.g. `2048`) |
| `GGML_XDNA_TILE_N` | N tile size (must match xclbin compile params, e.g. `64`) |

### Additional Slots (2–4)

Repeat the above pattern with `_2`, `_3`, `_4` suffixes:

```bash
GGML_XDNA_XCLBIN_PATH_2=...
GGML_XDNA_INSTR_PATH_2=...
GGML_XDNA_TILE_K2=4096
GGML_XDNA_TILE_M2=2048
GGML_XDNA_TILE_N2=64
```

The backend picks the slot whose `TILE_K` matches the current matmul's K dimension. Matmuls with K values not covered by any slot fall back to CPU automatically.

### Tuning

| Variable | Default | Description |
|----------|---------|-------------|
| `GGML_XDNA_MIN_N` | — | Minimum N dimension to attempt NPU dispatch (set to `2` to maximise coverage) |
| `GGML_XDNA_MIN_BATCH` | `32768` | Minimum M×N×K product to offload |
| `GGML_XDNA_TIMEOUT_MS` | `5000` | Per-tile kernel timeout in ms |

---

## Interactive chat

```bash
./build/bin/llama-cli \
  -m models/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf \
  --chat-template llama3 \
  -i \
  -n -1
```

---

## Benchmarking

### Throughput benchmark

```bash
./build/bin/llama-bench \
  -m models/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf \
  -p 512 -n 64 -r 3
```

Output is a markdown table with `pp` (prompt processing) and `tg` (token generation) rows showing `t/s ± stddev`.

### Context-length sweep

```bash
bash tools/bench-context.sh
```

Runs CPU-only, NPU (ub=512), NPU (ub=2048), and Vulkan across pp=512/2048/4096/8192. Takes 20–40 minutes total.

### Power measurement

```bash
# NPU power
bash tools/bench-power.sh --npu

# Vulkan power
bash tools/bench-power.sh --vulkan
```

Reports prefill t/s, decode t/s, average SoC power (PPT in watts), and energy per decode token (J/tok).

---

## NPU Mode Toggle (Phase 12)

Two xclbin configurations are available for different workloads:

| Mode | Micro-tile | TILE_N | Best for |
|------|-----------|--------|----------|
| `prefill` (default) | 64×64×64 | 256 | Prompt processing (batch N > 1) |
| `decode` | 128×128×16 | 64 | Single-token generation |

Switch between them at the shell:

```bash
npu-mode decode    # switch to 128×128×16 decode tiles
npu-mode prefill   # switch back to 4-col prefill tiles (default)
npu-mode           # print current mode
```

The toggle sources `~/.npu-decode.env` or `~/.npu-prefill.env`, which set all 4 xclbin slot paths and tile dimensions. Default at shell startup is `prefill`.

> **Why not load both sets simultaneously?** The `find_slot` logic picks the best-fit slot by tile_n. With both loaded, decode slots (tile_n=64) would steal small-batch prefill dispatches (N < 256) from the prefill xclbins, silently degrading prefill throughput. A toggle avoids this interference.

---

## Switching backends

### Force Vulkan only (NPU disabled)

```bash
GGML_BACKEND_PATH=$(realpath ./build/bin/libggml-vulkan.so) \
  ./build/bin/llama-cli -m models/... -ngl 99 -p "..." -n 64
```

`-ngl 99` offloads all layers to the GPU.

### Force CPU only

```bash
# Physically hide both .so files so GGML_BACKEND_DL can't auto-discover them
mv build/bin/libggml-xdna.so   build/bin/libggml-xdna.so.hidden
mv build/bin/libggml-vulkan.so build/bin/libggml-vulkan.so.hidden

./build/bin/llama-cli -m models/... -p "..." -n 64

# Restore
mv build/bin/libggml-xdna.so.hidden   build/bin/libggml-xdna.so
mv build/bin/libggml-vulkan.so.hidden build/bin/libggml-vulkan.so
```

> **Why physical hide?** With `GGML_BACKEND_DL=ON`, llama.cpp scans the binary directory for `libggml-*.so` at startup and loads every one it finds. Setting `GGML_BACKEND_PATH` to empty or a different value does not prevent auto-discovery of other backends. The only reliable isolation is renaming the files.
