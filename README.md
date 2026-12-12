# qwen4-baremetal (v1.1.0)

Zero-dependency, bare-metal **C11 + ARM64 NEON (`vdotq_s32` / `vmmlaq_s32`) + pthreads** inference engine for **Qwen4-35B-A3B** (+ 20.5B Engram table = **55.5B total parameters**) on Apple Silicon Macs (M1 / M2 / M3 / M4) with **16 GB unified memory**.

No `llama.cpp`. No Apple Metal / Accelerate SDK. No pip or npm packages. Just pure C11, POSIX, `<arm_neon.h>`, and Python 3 stdlib.

---

## What's New in v1.1.0

- **Chunk-256 Batched Prefill (~2× faster prompt processing, up to 30+ tok/s warm, 0 extra permanent RAM):**
  - Unpack-once **1×4 NEON DotProd** GEMM kernels across all 12 quant formats (`IQ2_XXS`/`XS`/`S`, `IQ3_XXS`, `Q4_K`/`Q5_K`/`Q6_K`, `Q8_0`, `IQ4_NL`, `BF16`/`F16`/`F32`) + **2×4 hardware ARMv8.6 I8MM (`vmmlaq_s32`)** tiles for `Q8_0` on M2–M4 (with automatic M1 fallback).
  - Token-grouped MoE routing (each active expert loaded **once** for all routed tokens) and single-barrier L2-hot DeltaNet prefill.
  - Bit-exact numerical parity vs. token-by-token prefill (`pf_diff = 0.000000`, `dec_diff = 0.000000` in `test_suite`).
- **Configurable Expert Pinning (`--pin-experts-gb <N>`):** Optionally pin full early routed-expert layers (`blk.00..K-1`, ~206 MiB/layer) into anonymous RAM via `F_NOCACHE` `pread()` with zero double-caching and zero `madvise` syscalls on pinned layers.
  - On **16 GB Macs**: `0G` (`--pin-non-experts` only) or `1–2G` stay in **Green** macOS memory pressure (`2G` cuts SSD faults by up to **-71%** and lifts `neon_en` to **14.01 tok/s** decode & **19.3 tok/s** prefill).
  - On **24–32+ GB Macs**: pass `--pin-experts-gb 4` to `8.7` to pin most or all MoE experts in RAM.
- **Dashboard Improvements:** `1024`-token preset defaults (full coding outputs), live `Exp Pin` selector (`0G / 1G / 2G / 3G`), scrollable right telemetry pane, direct `PNG` export in the Saved Benchmarks table, and fixed Share Card text alignment.

---

## Measured v1.1.0 Benchmarks (Fanless MacBook Air M2, 16 GB RAM, 4 P-Cores)

Deterministic greedy (`temp=0`, `seed=42`) benchmarks running **Qwen4-35B-A3B `UD-IQ2_XXS`** (`10.60 GiB` trunk + `10.73 GiB` SSD-streamed Engram):

| Benchmark Preset | Prefill (`v1.0` → `v1.1 0G` / `2G`) | Decode Avg (`0G` / `2G`) | p10 (`0G` / `2G`) | RAM RSS (`0G` / `2G`) |
| :--- | ---: | ---: | ---: | ---: |
| **Standard (NEON)** | 7.4 → **14.2** / **19.3 tok/s** (+161%) | 13.64 / **14.01 tok/s** | 10.92 / **12.30 tok/s** | 6.86 / 6.48 GiB |
| **Engram Facts** | 10.2 → **19.7** / **19.6 tok/s** (+93%) | **13.75** / 13.38 tok/s | **12.21** / 11.94 tok/s | 7.32 / 6.62 GiB |
| **Reasoning (`<think>`)** | 9.8 → **16.4** / **18.9 tok/s** (+93%) | **13.28** / **13.28 tok/s** | 11.40 / **11.43 tok/s** | 7.37 / 6.51 GiB |
| **Coding (C11)** | 10.9 → **15.4** / **18.3 tok/s** (+68%) | **12.86** / 12.13 tok/s | **11.00** / 10.36 tok/s | 7.47 / 6.46 GiB |

* **Warm repeat / multi-turn prefill:** up to **30.7 tok/s** (`1.37s` for 42 prompt tokens; **26.6 tok/s** on 211-token prompts).
* **0 Swap, Green Memory Pressure** on 16 GB unified memory (both `0G` and `2G` modes).
* **Ultra-low-RAM mode** (`./start.sh --no-pin`): drops RSS further to **5.9–6.1 GiB** while still sustaining **10.1–12.2 tok/s**.
* **Engram SSD latency**: >99% hidden behind Layer-0 compute via async `F_NOCACHE` prefetching.

---

## Quickstart (3 Commands)

Requires macOS on Apple Silicon (M1–M4), Apple Command Line Tools (`xcode-select --install`), Python 3, and ~21.4 GiB free disk space for the model weights.

```bash
tar -xzf qwen4-baremetal-v1.1.0.tar.gz
cd qwen4-baremetal-v1.1.0
./start.sh
```

`start.sh` compiles `./qwen4` natively for your Mac in ~1 second, offers to stream & pack the `UD-IQ2_XXS` weights directly from Hugging Face (no intermediate 21 GB copy needed, resumable), and opens the live **Dashboard & Chat UI** at **http://127.0.0.1:8420**.

*(To start with 2 GiB of expert layers pinned as well, run `./start.sh --pin-experts-gb 2`, or switch live inside the Dashboard's Memory panel.)*

---

## Architecture Highlights

- **128-Byte Cache-Line Aligned `.q4bin` Trunk (`10.60 GiB`)**: Preserves Unsloth's imatrix-calibrated `UD-IQ2_XXS` blocks with 0% double-quantization loss (`IQ2_XXS`/`IQ2_XS`/`IQ2_S`/`IQ3_XXS` routed experts + `Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`/`BF16` attention, DeltaNet, Hyper-Connections, shared experts, and `lm_head`), automatically skipping `blk.40.*` (MTP head, saving ~464 MiB).
- **SSD-Streamed `.engram` Table (`10.73 GiB`, 20.5B Params)**: Uses `F_NOCACHE` + 4 KB-aligned `pread()` so random reads from the 160M-row `IQ4_NL` Engram table never pollute macOS's page cache or evict MoE experts. Decode prefetches all 16 rows on a background thread before Layer 0; prefill deduplicates, sorts by offset, and fetches in parallel.
- **4-Row Decode + 1×4 / I8MM 2×4 Prefill NEON Kernels + Fused MoE**: Pre-fused 7-bit sign LUTs, in-register `vpaddq_s32` reductions, fused `gate+up` SwiGLU, direct weighted `down`-projection accumulation, single-barrier dynamic work-stealing MoE, and token-grouped batched MoE prefill.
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

# Single prompt (direct answer, hot non-experts + 2 GiB expert layers pinned)
./qwen4 --model weights/model.q4bin --engram weights/model.engram \
  --pin-non-experts --pin-experts-gb 2 --no-think \
  -p "Explain ARM64 NEON DotProd in 3 sentences." -n 256

# Interactive multi-turn terminal chat
./qwen4 --model weights/model.q4bin --engram weights/model.engram --pin-non-experts --chat

# Live Dashboard & Benchmark UI (http://127.0.0.1:8420)
python3 dashboard/server.py --tag v1.1.0 --pin-non-experts --pin-experts-gb 2
```

---

## Credits & License

- **Authors:** Paul Lorenz & Gemini 4 Neon
- **Engine, Packer & Dashboard:** MIT License — see [LICENSE](LICENSE).
- **Model Weights:** `unsloth/Qwen4-35B-A3B-GGUF` (`UD-IQ2_XXS`), streamed directly from Hugging Face and subject to the upstream Qwen4 model license.
