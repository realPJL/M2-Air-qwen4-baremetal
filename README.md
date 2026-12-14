# qwen4-baremetal (v1.2.0)

Zero-dependency, bare-metal **C11 + ARM64 NEON (`vdotq_s32` / `vmmlaq_s32`) + pthreads** inference engine for **Qwen4-35B-A3B** (+ 20.5B Engram table = **55.5B total parameters**) on Apple Silicon Macs (M1 / M2 / M3 / M4) with **16 GB unified memory**.

No `llama.cpp`. No Apple Metal / Accelerate SDK. No pip or npm packages. Just pure C11, POSIX, `<arm_neon.h>`, and Python 3 stdlib.

---

## What's New in v1.2.0

- **Phase-Aware Hybrid P+E Core Scheduling (Default: `4P Decode / All P+E Prefill`):**
  - Dual-channel 128-byte cache-line-separated pthread pool (`q4_pool_create_hybrid`): during latency-sensitive **Decode** (~350 short barriers/token), only the P-Core cluster runs (keeping the shared 16 MB L2 hot, ~42% total CPU, with E-Core helpers asleep at 0% CPU and zero cross-cluster cache snooping).
  - During compute-bound **Batched Prefill** (`q4_prefill`), all P+E cores automatically wake up (`8` threads on M1/M2/M3 Air) with lock-free **Dynamic Chunk Work-Stealing** across NEON GEMM, DeltaNet, QSA, and token-grouped MoE — lifting prefill speed to **25.9–39.3 tok/s** (cutting TTFT down to **1.07–1.86s**!) with bit-exact parity (`pf_diff = 0.0000000`, `dec_diff = 0.0000000`).
- **Vectorized NEON Math & Quantization (`5×` faster non-linearities & `q8_k`):**
  - 4-wide NEON `expf` / `sigmoid` / `silu` (`max_err < 6e-8`) across Hyper-Connections, PLE, DeltaNet, QSA, and fused MoE SwiGLU.
  - Branchless NEON abs-max in `q4_quantize_q8_k`, pruned redundant activation quantization passes, and macOS `QOS_CLASS_USER_INTERACTIVE` worker hints.
- **Smart Auto-Defaults & Live Dashboard Controls:**
  - `start.sh` automatically configures `P-Cores Decode / All P+E Prefill` and pins `2 GiB` of early expert layers (`--pin-experts-gb 2`) on `>=16 GB` Macs (staying in **Green** macOS memory pressure at ~6.8 GiB RSS).
  - Dashboard adds a live **Thread Profile** switcher (`Hybrid 4P/8T`, `Hybrid 4P/7T`, `4P Only`, `6T/7T/8T Uniform`) right next to `Hot` and `Exp Pin`.

---

## Measured Progression (Fanless MacBook Air M2, 16 GB RAM)

Deterministic greedy (`temp=0`, `seed=42`) benchmarks running **Qwen4-35B-A3B `UD-IQ2_XXS`** (`10.60 GiB` trunk + `10.73 GiB` SSD-streamed Engram, `2G` expert pin on `v1.1`/`v1.2`):

| Benchmark Preset | `v1-baseline` | `v1.0.0` (`pin`) | `v1.1.0` (`2G`) | **`v1.2.0` (`4P Dec / 8T PF`)** |
| :--- | :---: | :---: | :---: | :---: |
| **Standard (NEON)** | 10.21 *(pf 3.1)* | 13.08 *(pf 7.4)* | 14.01 *(pf 19.3)* | **15.63 tok/s** *(pf **39.3**, TTFT **1.07s**)* |
| **Engram Facts** | 10.10 *(pf 5.1)* | 13.44 *(pf 10.2)* | 13.38 *(pf 19.6)* | **14.13 tok/s** *(pf **26.4**, TTFT **1.48s**)* |
| **Reasoning (`<think>`)** | 9.00 *(pf 5.5)* | 13.30 *(pf 9.8)* | 13.28 *(pf 18.9)* | **13.88 tok/s** *(pf **33.2**, TTFT **1.23s**)* |
| **Coding (C11, 1024 cap)** | 8.55 *(pf 4.5)* | 12.57 *(pf 10.9)* | 12.13 *(pf 18.3)* | **13.19 tok/s** *(pf **25.9**, TTFT **1.86s**)* |
| **4-Preset Average** | 9.46 *(pf 4.6)* | 13.10 *(pf 9.6)* | 13.20 *(pf 19.0)* | **14.21 tok/s** *(pf **31.2**, TTFT **1.41s**)* |

* **6.8× faster prefill** (`4.6` → `31.2 tok/s` average, up to **39.3 tok/s** / **1.07s TTFT**) and **+50% faster decode** (`9.46` → `14.21 tok/s`, up to **15.63 tok/s**, peak **17.24 tok/s**) vs. `v1-baseline`.
* **0 Swap, Green Memory Pressure** on 16 GB unified RAM (~6.6–7.3 GiB RSS, **~42% average CPU** during decode).
* **Ultra-low-RAM mode** (`./start.sh --no-pin`): drops RSS further to **5.9–6.1 GiB** while still sustaining **10.1–12.2 tok/s**.
* **24–32+ GB Macs:** pass `--pin-experts-gb 4` up to `8.7` to pin most or all MoE experts in RAM.
* **Engram SSD latency:** >99% hidden behind Layer-0 compute via async `F_NOCACHE` prefetching.

---

## Quickstart (3 Commands)

Requires macOS on Apple Silicon (M1–M4), Apple Command Line Tools (`xcode-select --install`), Python 3, and ~21.4 GiB free disk space for the model weights.

```bash
# Option A: Clone from GitHub
git clone https://github.com/realPJL/M2-Air-qwen4-baremetal.git
cd M2-Air-qwen4-baremetal
./start.sh

# Option B: From a release archive
tar -xzf qwen4-baremetal-v1.2.0.tar.gz
cd qwen4-baremetal-v1.2.0
./start.sh
```

`start.sh` compiles `./qwen4` natively for your Mac in ~1 second, offers to stream & pack the `UD-IQ2_XXS` weights directly from Hugging Face (no intermediate 21 GB copy needed, resumable), and opens the live **Dashboard & Chat UI** at **http://127.0.0.1:8420**.

---

## Architecture Highlights

- **128-Byte Cache-Line Aligned `.q4bin` Trunk (`10.60 GiB`)**: Preserves Unsloth's imatrix-calibrated `UD-IQ2_XXS` blocks with 0% double-quantization loss (`IQ2_XXS`/`IQ2_XS`/`IQ2_S`/`IQ3_XXS` routed experts + `Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`/`BF16` attention, DeltaNet, Hyper-Connections, shared experts, and `lm_head`), automatically skipping `blk.40.*` (MTP head, saving ~464 MiB).
- **SSD-Streamed `.engram` Table (`10.73 GiB`, 20.5B Params)**: Uses `F_NOCACHE` + 4 KB-aligned `pread()` so random reads from the 160M-row `IQ4_NL` Engram table never pollute macOS's page cache or evict MoE experts. Decode prefetches all 16 rows on a background thread before Layer 0; prefill deduplicates, sorts by offset, and fetches in parallel.
- **4-Row Decode + 1×4 / I8MM 2×4 Prefill NEON Kernels + Fused MoE**: Pre-fused 7-bit sign LUTs, in-register `vpaddq_s32` reductions, 4-wide NEON `expf`/`sigmoid`/`silu`, fused `gate+up` SwiGLU, direct weighted `down`-projection accumulation, single-barrier dynamic work-stealing MoE, and token-grouped batched MoE prefill.
- **Phase-Aware Hybrid P+E Thread Pool**: Dual-channel `pthread` barrier isolates P-Cores in Cluster 0 during Decode and wakes all P+E cores with dynamic work-stealing for Batched Prefill.
- **macOS Memory Tuning**: Selective `MADV_RANDOM` on unpinned 3D routed-expert tensors, post-router parallel `MADV_WILLNEED` expert prefetching with Shared-Expert-First scheduling, `--pin-non-experts` (`1.66 GiB` always-active non-expert weights), and `--pin-experts-gb` (`F_NOCACHE` `pread()` into anonymous RAM without double-caching).
- **Complete Qwen4-Exp (`qwen4_exp`) Math**:
  - 4-stream **Hyper-Connections** (`hc_count = 4`, `hc_low_rank = 256`)
  - **PLE / Engram** at Layer 1 (`blk.1`) with exact 64-bit multiplicative-XOR prime hashing, EOS window cutoff, signed-sqrt sigmoid gating, and dilated causal depthwise `conv1d` (`kernel=4, dilation=3`)
  - 30 **Gated DeltaNet** linear-attention layers (~60 MB fixed FP32 state) with fused 2-pass NEON state updates and sigmoid-gated RMSNorm
  - 10 **Qwen Sparse Attention (QSA)** layers (2 KV heads, Partial RoPE `64/256`, Chunk-4 Indexer with top-512 block selection)
  - Embedded **Pure-C Qwen Byte-Level BPE tokenizer** inside `model.q4bin`.

---

## Manual CLI & Build Usage

```bash
# Build & run unit/parity test suite (creates a tiny synthetic model if needed)
make all
python3 tools/pack_q4bin.py --synthetic /tmp/q4_test_synth
make test

# Pack real weights directly via HTTP streaming (or pass --local-shard1 / --local-shard2)
python3 tools/pack_q4bin.py --out-dir weights

# Single prompt (auto 4P decode / 8T prefill, hot non-experts + 2 GiB expert layers pinned)
./qwen4 --model weights/model.q4bin --engram weights/model.engram \
  --pin-non-experts --pin-experts-gb 2 --no-think \
  -p "Explain ARM64 NEON DotProd in 3 sentences." -n 256

# Interactive multi-turn terminal chat
./qwen4 --model weights/model.q4bin --engram weights/model.engram --pin-non-experts --pin-experts-gb 2 --chat

# Live Dashboard & Benchmark UI (http://127.0.0.1:8420)
python3 dashboard/server.py --tag v1.2.0 --pin-non-experts --pin-experts-gb 2
```

---

## Credits & License

- **Authors:** Paul Lorenz & Gemini 4 Neon
- **Engine, Packer & Dashboard:** MIT License — see [LICENSE](LICENSE).
- **Model Weights:** `unsloth/Qwen4-35B-A3B-GGUF` (`UD-IQ2_XXS`), streamed directly from Hugging Face and subject to the upstream Qwen4 model license.
