# Setup Guide

## Hardware Requirements

- **CPU/NPU**: AMD Ryzen AI MAX series (Strix Halo — e.g., Ryzen AI MAX 385, MAX 395)
- **NPU**: RyzenAI-npu5 (XDNA2 silicon), exposed as `/dev/accel/accel0`
- **OS**: Linux — tested on CachyOS 6.19 with the `amdxdna` kernel driver
- **RAM**: 30 GiB or more recommended for 8B models at full context

> **Note:** This does NOT work on older Ryzen AI 300 (Phoenix/Hawk Point) or Ryzen AI 9 HX processors — those use an older NPU revision. XDNA2 / npu5 is required.

---

## 1. Kernel Driver

The `amdxdna` driver must be loaded and `/dev/accel/accel0` must exist.

```bash
# Verify
ls -la /dev/accel/accel0
```

If missing, you need either a recent mainline kernel (6.11+) or a distro that patches it in. CachyOS 6.19 ships it by default.

---

## 2. XRT (Xilinx Runtime)

XRT provides the userspace library and headers for communicating with the NPU.

**Required version:** 2.21.75 or newer.

Install from the [AMD XRT GitHub releases](https://github.com/Xilinx/XRT/releases) or your distro's package manager if it provides XRT:

```bash
# Arch / CachyOS (AUR)
yay -S xrt-bin

# Verify
xrt-smi examine | head -5
```

The build system looks for XRT headers in the standard system paths. If installed to a non-standard prefix, set `XRT_DIR` when running CMake.

---

## 3. Set memlock to unlimited

XRT uses DMA buffer pinning which requires unlimited locked memory. Without this, `xclBOAlloc` or `xclSyncBO` will fail with permission errors.

```bash
# Create override (one-time, requires sudo)
sudo mkdir -p /etc/systemd/system/user@.service.d
sudo tee /etc/systemd/system/user@.service.d/memlock.conf <<'EOF'
[Service]
LimitMEMLOCK=infinity
EOF
sudo systemctl daemon-reload
```

**Log out and back in**, then verify:

```bash
ulimit -Hl   # must print: unlimited
ulimit -Sl   # must print: unlimited
```

---

## 4. Build the xclbins

xclbins are compiled NPU kernels. You need one per K dimension (the inner matrix dimension). For LLaMA-family 8B models, you need four K values:

| K value | Layer type |
|---------|-----------|
| 2048 | Attention Q/K/V/O projections |
| 4096 | FFN gate/up in some configs |
| 5632 | FFN down projections (LLaMA-3 8B) |
| 14336 | FFN gate/up projections (LLaMA-3 8B) |

### Prerequisites

```bash
# mlir-aie (the AMD AIE compiler toolchain)
git clone https://github.com/Xilinx/mlir-aie
cd mlir-aie
# Follow mlir-aie build instructions for your platform
# (requires LLVM/MLIR — can take 30-60 min to build)
```

### Building each xclbin

From the `mlir-aie/programming_examples/basic/matrix_multiplication/single_core` directory:

```bash
# K=2048 (attention layers)
make dtype_in=i8 dtype_out=i32 AIE_TARGET=aie2p \
     M=2048 K=2048 N=64 m=64 k=64 n=64 n_aie_cols=1

# K=4096
make dtype_in=i8 dtype_out=i32 AIE_TARGET=aie2p \
     M=2048 K=4096 N=64 m=64 k=64 n=64 n_aie_cols=1

# K=5632 (FFN down, LLaMA-3 8B)
make dtype_in=i8 dtype_out=i32 AIE_TARGET=aie2p \
     M=2048 K=5632 N=64 m=64 k=64 n=64 n_aie_cols=1

# K=14336 (FFN gate/up, LLaMA-3 8B)
make dtype_in=i8 dtype_out=i32 AIE_TARGET=aie2p \
     M=2048 K=14336 N=64 m=64 k=64 n=64 n_aie_cols=1
```

Each build produces two files: a `.xclbin` and a `_sequence.bin`. Copy them to a directory you'll reference at runtime, e.g., `~/xclbin/`.

> **Tip:** Building mlir-aie and the xclbins is the hardest part. On a fast machine it takes 45–90 minutes. The resulting `.xclbin` files are portable — you don't need to rebuild them per inference run.

---

## 5. Build llama.cpp (this fork)

```bash
git clone https://github.com/BrandedTamarasu-glitch/OllamaAMDNPU.git
cd OllamaAMDNPU

cmake -B build \
  -DGGML_XDNA=ON \
  -DGGML_VULKAN=ON \
  -DGGML_BACKEND_DL=ON \
  -DGGML_NATIVE=OFF \
  -DBUILD_SHARED_LIBS=ON

cmake --build build --parallel
```

**Flag notes:**
- `GGML_XDNA=ON` — builds the XDNA2 NPU backend
- `GGML_VULKAN=ON` — also builds Vulkan backend (needed for comparison / fallback)
- `GGML_BACKEND_DL=ON` — backends are dynamically loaded `.so` files; llama-cli auto-discovers them from the binary's directory
- `GGML_NATIVE=OFF` — avoid AVX-512 mismatches if distributing binaries

Build artifacts:
```
build/bin/llama-cli          ← interactive inference
build/bin/llama-bench        ← benchmarking
build/bin/libggml-xdna.so    ← XDNA NPU backend
build/bin/libggml-vulkan.so  ← Vulkan iGPU backend
```

---

## 6. Set environment variables

Use the provided template rather than writing exports by hand — it has inline `make` commands for each xclbin and explains what each variable does:

```bash
cat tools/env-template.sh
```

Copy the block into your `~/.zshrc` or `~/.bashrc`, then edit the two things that are specific to your machine:

1. **`REPO`** — path to where you cloned OllamaAMDNPU
2. **xclbin paths** — where you put the `.xclbin` and `_sequence.bin` files from step 4

```bash
# Example — adjust paths to match your system
REPO=~/OllamaAMDNPU

export GGML_BACKEND_PATH=$REPO/build/bin/libggml-xdna.so

export GGML_XDNA_XCLBIN_PATH=~/xclbin/k2048.xclbin
export GGML_XDNA_INSTR_PATH=~/xclbin/k2048_sequence.bin
export GGML_XDNA_TILE_M=2048
export GGML_XDNA_TILE_K=2048
export GGML_XDNA_TILE_N=64
# ... (slots 2–4 follow the same pattern — see env-template.sh for all 4)

export GGML_XDNA_MIN_N=2
```

> **GGML_XDNA_MIN_N=2** forces the NPU to attempt all matmuls with N ≥ 2. Without it, very small decode-phase matmuls are skipped and fall to CPU.

Source after editing:
```bash
source ~/.zshrc
```

---

## 7. Validate your setup

Before running inference, use the preflight check script to confirm every prerequisite is met:

```bash
cd /path/to/OllamaAMDNPU
bash tools/setup-check.sh
```

The script checks each of the 6 areas above and gives you a clear pass/fail with a numbered list of what to fix:

```
1. Hardware & kernel driver
✔  /dev/accel/accel0 present (amdxdna driver loaded)
✔  Current user can read /dev/accel/accel0

2. XRT (Xilinx Runtime)
✔  xrt-smi found (version: 2.21.75)
✔  libxrt_coreutil.so found in ldconfig cache

3. Locked memory limit
✔  memlock is unlimited (hard: unlimited, soft: unlimited)

4. llama.cpp build
✔  llama-cli and llama-bench present in build/bin/
✔  libggml-xdna.so present
✔  libggml-vulkan.so present

5. Environment variables
✔  GGML_BACKEND_PATH=/path/to/build/bin/libggml-xdna.so
✔  slot1 (K=2048): xclbin found
✔  slot1: instruction file found
✔  slot2 (K=4096): xclbin found
...
✔  4 xclbin slots configured

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Summary:  17 passed  |  0 warnings  |  0 failed
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

All checks passed — you are ready to run NPU inference.

Quick start:
  ./build/bin/llama-cli -m models/<your-model>.gguf -p "Hello" -n 64
```

If anything fails, the script prints the exact fix command under "What to do next". Fix the flagged items, re-run, and continue until all checks pass.

If you see `ggml_xdna: init failed` during actual inference after all checks pass, see the [Troubleshooting](Troubleshooting) page.
