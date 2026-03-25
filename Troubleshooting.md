# Troubleshooting

## NPU not initialising

### `ggml_xdna: init failed` or no NPU messages at startup

**Check 1: Is `/dev/accel/accel0` present?**
```bash
ls -la /dev/accel/accel0
# If missing: amdxdna kernel driver is not loaded
```
You need kernel 6.11+ or a distro patch. CachyOS 6.19 has it. Ubuntu/Fedora may need a custom kernel.

**Check 2: Can you access the device?**
```bash
groups | grep video
# Your user needs to be in the 'video' group, or /dev/accel/accel0 must be world-readable
```

**Check 3: Is GGML_BACKEND_PATH set to the XDNA .so?**
```bash
echo $GGML_BACKEND_PATH
# Should print the path to libggml-xdna.so
ls -la $GGML_BACKEND_PATH
```

**Check 4: Are the xclbin files accessible?**
```bash
ls -la $GGML_XDNA_XCLBIN_PATH
ls -la $GGML_XDNA_INSTR_PATH
```

---

## DMA buffer allocation failure

### `xclBOAlloc failed` or `mmap failed`

**Problem:** memlock limit is not set to unlimited.

**Fix:**
```bash
# Check current limit
ulimit -Hl
# If not 'unlimited', follow the memlock setup in Setup Guide

# Quick check without logout:
sudo prlimit --pid $$ --memlock=unlimited:unlimited
```

Permanent fix requires the systemd override + logout.

---

## NPU times out mid-inference

### `ggml_xdna: kernel timeout` or hanging inference

The per-tile timeout (`GGML_XDNA_TIMEOUT_MS`, default 5000 ms) was exceeded.

**Cause 1:** The xclbin tile dimensions don't match what was compiled. Double-check your env vars match the `make` parameters used when building the xclbin.

**Cause 2:** The NPU is in a bad state. Try:
```bash
# Reset XRT context
sudo rmmod amdxdna && sudo modprobe amdxdna
```

**Cause 3:** System thermal throttling. Check thermals:
```bash
cat /sys/class/thermal/thermal_zone*/temp
```

Increase the timeout if the hardware is just slow:
```bash
export GGML_XDNA_TIMEOUT_MS=15000
```

---

## Only seeing CPU speed (no NPU speedup)

### Prefill is ~4 t/s — same as CPU baseline

**Problem:** The XDNA backend is not being loaded.

**Check:**
```bash
# Should show init lines at startup
./build/bin/llama-cli -m ... -p "test" -n 1 2>&1 | grep ggml_xdna
```

If no `ggml_xdna:` lines appear, the backend isn't loading.

**Fix 1:** Verify `GGML_BACKEND_PATH` points to `libggml-xdna.so` (not vulkan):
```bash
echo $GGML_BACKEND_PATH
```

**Fix 2:** Check that `libggml-xdna.so` is not renamed to `.hidden` from a previous interrupted benchmark run:
```bash
ls build/bin/libggml-xdna.so*
# If you see libggml-xdna.so.hidden, rename it back:
mv build/bin/libggml-xdna.so.hidden build/bin/libggml-xdna.so
```

**Fix 3:** Check that `GGML_XDNA_TILE_K` matches the xclbin's K. If the K doesn't match any slot, all matmuls fall through to CPU.

---

## Vulkan not working in Vulkan mode

### Vulkan shows CPU-equivalent speed (~4 t/s instead of 600+ t/s)

**Problem:** `libggml-vulkan.so` was hidden (renamed to `.hidden`) and not restored.

```bash
ls build/bin/libggml-vulkan.so*
# If hidden:
mv build/bin/libggml-vulkan.so.hidden build/bin/libggml-vulkan.so
```

**Also check:** when running Vulkan mode manually, you need `-ngl 99` to offload layers to GPU:
```bash
GGML_BACKEND_PATH=$(realpath ./build/bin/libggml-vulkan.so) \
  ./build/bin/llama-cli -m models/... -ngl 99 -p "..." -n 64
```

Without `-ngl 99`, only the compute goes through Vulkan but weight storage stays on CPU — speed will be limited.

---

## bench-power.sh shows n/a for t/s

**Problem:** This happened historically with `llama-cli` which writes timing to `/dev/tty`. The current `bench-power.sh` uses `llama-bench` which writes to stdout.

If you're seeing n/a, check whether `llama-bench` produced output:
```bash
./build/bin/llama-bench -m models/... -p 160 -n 30 -r 1 2>/dev/null
# Should produce a markdown table with pp and tg rows
```

If the table is empty, check:
- Model path is correct
- No flags that `llama-bench` doesn't support (no `-c`, no `-ngl` without Vulkan, etc.)

---

## Build errors

### `XRT not found` during CMake

```bash
cmake -B build -DGGML_XDNA=ON -DXRT_DIR=/path/to/xrt ...
```

Or install XRT to a standard path (`/usr/local`, `/opt/xilinx/xrt`).

### `undefined reference to xclBOAlloc`

XRT headers are found but the shared library isn't linked. Check that `libxrt_coreutil.so` is in your library path:
```bash
ldconfig -p | grep xrt
```

---

## Memory / OOM

### Process killed during inference at long context

8B model Q4_K_M: ~4.6 GiB model + KV cache.

KV cache size (rough estimate):
- 8k context: ~1.0 GiB
- 16k context: ~2.0 GiB
- 32k context: ~4.0 GiB

Total at 32k: ~8.6 GiB. 16 GiB RAM systems will be tight. 30 GiB is comfortable at 8k; 32k requires >12 GiB free.

Check KV cache size being allocated:
```bash
./build/bin/llama-cli -m models/... -c 8192 -p "test" -n 1 2>&1 | grep -i "kv cache"
```

---

## `gh` CLI auth issues (contributor note)

If you have multiple GitHub accounts configured and `gh repo edit` returns 404:

```bash
# Switch to the repo owner account
gh auth switch --user BrandedTamarasu-glitch

# Verify
gh auth status
```
