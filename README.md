# qwen4-baremetal (v1.3.0)

Zero-dependency, bare-metal **C11 + ARM64 NEON (`vdotq_s32` / `vmmlaq_s32`) + pthreads** inference engine for **Qwen4-35B-A3B** (+ 20.5B Engram table = **55.5B total parameters**) on Apple Silicon Macs (M1 / M2 / M3 / M4) with **16 GB unified memory**.

No `llama.cpp`. No Apple Metal / Accelerate SDK. No pip or npm packages. Just pure C11, POSIX, `<arm_neon.h>`, and Python 3 stdlib.

---

## What's New in v1.3.0

- **Native `blk.40` Multi-Token Prediction (MTP) Speculative Decoding (100% Lossless):**
  - Streams the native 464 MiB `blk.40` QSA + MoE MTP head directly from Hugging Face into `weights/model.mtp` (`--only-mtp` / `--with-mtp`).
  - Pins `blk.40`'s 32.2 MiB non-expert weights + 48 hot-expert slots in RAM and drafts candidate tokens in ~7 ms/step.
  - Verifies `[cur_tok, draft_1..K]` in a single batched trunk pass with **Hybrid-7T P+E scheduling** (`1.20×` of `B=1` latency for 2 tokens), **parallel L2 DeltaNet + PLE checkpointing/rollback** (~0.35 ms on reject, 0 ms on accept), and **exact lossless verification** (bit-exact greedy at `temp=0`, Leviathan et al. rejection sampling at `temp > 0`).
  - Achieves **64.8%–96.3% acceptance** (avg **84.1%**) across all 4 presets — boosting average decode throughput by **+27.4%** over `v1.2.0` (**18.10 tok/s avg**, **25.10 tok/s peak**).
- **Unpack-Once `1×2` / `1×3` / `1×4` NEON Kernels + Fused Batched Hyper-Connections:**
  - Dedicated unpack-once `1×2` kernels (`Q4_K`, `Q5_K`, `Q6_K`, `IQ2_XXS`, `IQ2_XS`, `F32`) with zero-stall `neon_hsum4_s32` reductions, branchless bulk `unpack_k4_scales()`, shift-based `Q5_K` 5th-bit extraction, 2-block software prefetching, and a 4-row NEON `F32` router kernel.
  - Fused parallel `hc_norm_quant` + `q4_hc_up_sigmoid_mix` / `q4_hc_up_sigmoid_mix_batch` eliminates the `hc_gate` intermediate buffer across all 80 Hyper-Connection calls per step.
- **Fill-Once Cross-Layer Hot-Expert Pinning & Async Batch Engram:**
  - `--pin-experts-gb 2` distributes **60 hot-expert slots/layer across all 40 layers** (instead of static Layer 0..9), admitting the hottest experts via `memcpy` + single `MADV_DONTNEED` with zero eviction thrashing of macOS's L2 page cache.
  - Persistent background **Async Batch Engram Prefetch** (`B ≤ 4`, zero `pthread_create` / `malloc` per cycle) hides SSD reads behind Layer-0 compute during speculative verification.
- **Selective Hybrid-7T `lm_head` & Live Dashboard MTP Switcher:**
  - Wakes 7T for the 350 MB `output.weight` projection during `B=1` decode and `B=2/3` verification.
  - Dashboard auto-enables `weights/model.mtp` (default `1D`) and adds a live **`MTP: OFF / 1D / 2D / 3D`** toggle with real-time acceptance-rate telemetry across KPI cards, Quick Evaluation, Markdown reports, and Share Card PNGs.

---

## Measured Progression (Fanless MacBook Air M2, 16 GB RAM)

Deterministic greedy (`temp=0`, `seed=42`, `max_tokens=1024`) benchmarks running **Qwen4-35B-A3B `UD-IQ2_XXS`** (`10.60 GiB` trunk + `10.73 GiB` SSD-streamed Engram + `0.46 GiB` `blk.40` MTP head on `v1.3.0`, `2G` hot-expert cache):

| Benchmark Preset | `v1-baseline` | `v1.0.0` (`pin`) | `v1.1.0` (`2G`) | `v1.2.0` (`4P/8T`) | **`v1.3.0` (`MTP 1D`)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Standard (NEON)** | 10.21 *(pf 3.1)* | 13.08 *(pf 7.4)* | 14.01 *(pf 19.3)* | 15.63 *(pf 39.3, TTFT 1.07s)* | **18.44 tok/s** *(pk **25.10**, pf **42.7**, TTFT **0.98s**)* |
| **Reasoning (`<think>`)** | 9.00 *(pf 5.5)* | 13.30 *(pf 9.8)* | 13.28 *(pf 18.9)* | 13.88 *(pf 33.2, TTFT 1.23s)* | **18.36 tok/s** *(MTP **96.3%**, pf 31.4, TTFT 1.31s)* |
| **Engram Facts** | 10.10 *(pf 5.1)* | 13.44 *(pf 10.2)* | 13.38 *(pf 19.6)* | 14.13 *(pf 26.4, TTFT 1.48s)* | **18.31 tok/s** *(MTP **85.7%**, pf 30.4, TTFT 1.29s)* |
| **Coding (C11)** | 8.55 *(pf 4.5)* | 12.57 *(pf 10.9)* | 12.13 *(pf 18.3)* | 13.19 *(pf 25.9, TTFT 1.86s)* | **17.30 tok/s** *(MTP **89.4%**, pf 33.9, TTFT 1.42s)* |
| **4-Preset Average** | 9.46 *(pf 4.6)* | 13.10 *(pf 9.6)* | 13.20 *(pf 19.0)* | 14.21 *(pf 31.2, TTFT 1.41s)* | **18.10 tok/s** *(pf **34.6**, TTFT **1.25s**, Ø MTP **84.1%**)* |

* **+91.3% faster decode** (`9.46` → **18.10 tok/s** average, up to **25.10 tok/s peak**) and **7.5× faster prefill** (`4.6` → **34.6 tok/s** average, **0.98s sub-second TTFT** on `neon_en`) vs. `v1-baseline`.
* **+27.4% faster decode** vs. `v1.2.0` (`14.21` → **18.10 tok/s**), with **+31–32%** gains on Reasoning (`<think>`) and C11 Coding.
* **0 Swap, ~7.3 GiB avg RSS** on 16 GB unified RAM (`6.77–7.75 GiB` across all 4 presets, ~66–74% total CPU utilizing P+E cores during speculative verification).
* **Ultra-low-RAM mode** (`./start.sh --no-pin --no-mtp`): drops RSS to **~6.0 GiB**.
* **24–32+ GB Macs:** pass `--pin-experts-gb 4` up to `8.7` to pin most or all MoE experts in RAM.
* **Upgrading from `v1.2.0`:** keep your existing `weights/model.q4bin` and `weights/model.engram` and stream only the 464 MiB MTP head via `python3 tools/pack_q4bin.py --only-mtp --out-dir weights`.

---

## Quickstart (3 Commands)

Requires macOS on Apple Silicon (M1–M4), Apple Command Line Tools (`xcode-select --install`), Python 3, and ~21.8 GiB free disk space for the model weights (`model.q4bin` + `model.engram` + `model.mtp`).

```bash
# Option A: Clone from GitHub
git clone https://github.com/realPJL/M2-Air-qwen4-baremetal.git
cd M2-Air-qwen4-baremetal
./start.sh

# Option B: From a release archive
tar -xzf qwen4-baremetal-v1.3.0.tar.gz
cd qwen4-baremetal-v1.3.0
./start.sh
```

`start.sh` compiles `./qwen4` natively for your Mac in ~1 second, offers to stream & pack the `UD-IQ2_XXS` trunk, Engram table, and `blk.40` MTP head directly from Hugging Face (no intermediate 21 GB copy needed, resumable), and opens the live **Dashboard & Chat UI** at **http://127.0.0.1:8420**.

---

## Architecture Highlights

- **128-Byte Cache-Line Aligned `.q4bin` Trunk (`10.60 GiB`) + `.mtp` Head (`0.46 GiB`)**: Preserves Unsloth's imatrix-calibrated `UD-IQ2_XXS` blocks with 0% double-quantization loss (`IQ2_XXS`/`IQ2_XS`/`IQ2_S`/`IQ3_XXS` routed experts + `Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`/`BF16` attention, DeltaNet, Hyper-Connections, shared experts, `lm_head`, and optional `blk.40` MTP head).
- **SSD-Streamed `.engram` Table (`10.73 GiB`, 20.5B Params)**: Uses `F_NOCACHE` + 4 KB-aligned `pread()` so random reads from the 160M-row `IQ4_NL` Engram table never pollute macOS's page cache or evict MoE experts. Both single-token decode and speculative `B ≤ 4` verification prefetch rows asynchronously on a persistent background thread hidden behind Layer-0 compute.
- **4-Row Decode + Unpack-Once `1×2` / `1×3` / `1×4` & I8MM `2×4` GEMM Kernels**: Pre-fused 7-bit sign LUTs, branchless `unpack_k4_scales()`, shift-based `Q5_K`, in-register `vpaddq_s32` reductions, 4-wide NEON `expf`/`sigmoid`/`silu`, fused `hc_mix`, fused `gate+up` SwiGLU, direct weighted `down`-projection accumulation, single-barrier dynamic work-stealing MoE, and token-grouped batched MoE.
- **Phase-Aware Hybrid P+E Thread Pool**: Dual-channel `pthread` barrier isolates P-Cores in Cluster 0 during `B=1` Decode and wakes E-Core helpers with dynamic work-stealing for Batched Prefill (`8T`), `B=2/3` Speculative Verification (`7T`), and `lm_head` (`7T`).
- **macOS Memory Tuning**: Fill-once Cross-Layer Hot-Expert Pinning (`--pin-experts-gb 2` → 60 slots/layer across all 40 layers without L2 page-cache thrashing), selective `MADV_RANDOM` on unpinned 3D routed-expert tensors, parallel worker-side `MADV_WILLNEED` prefetching, and `--pin-non-experts` (`1.66 GiB`).
- **Complete Qwen4-Exp (`qwen4_exp`) Math**:
  - 4-stream **Hyper-Connections** (`hc_count = 4`, `hc_low_rank = 256`)
  - **PLE / Engram** at Layer 1 (`blk.1`) with exact 64-bit multiplicative-XOR prime hashing, EOS window cutoff, signed-sqrt sigmoid gating, and dilated causal depthwise `conv1d` (`kernel=4, dilation=3`)
  - 30 **Gated DeltaNet** linear-attention layers (~60 MB fixed FP32 state + parallel L2 checkpointing/rollback for speculative decoding) with fused 2-pass NEON state updates and sigmoid-gated RMSNorm
  - 10 **Qwen Sparse Attention (QSA)** layers (2 KV heads, Partial RoPE `64/256`, Chunk-4 Indexer with top-512 block selection) + native **`blk.40` MTP** QSA+MoE drafter
  - Embedded **Pure-C Qwen Byte-Level BPE tokenizer** inside `model.q4bin`.

---

## Manual CLI & Build Usage

```bash
# Build & run unit/parity test suite (including bit-exact MTP verify+rollback tests)
make all
python3 tools/pack_q4bin.py --synthetic --out-dir /tmp/q4_test_synth
make test

# Pack full weights + MTP head directly via HTTP streaming
python3 tools/pack_q4bin.py --with-mtp --out-dir weights

# Or add only the 464 MiB MTP head to an existing v1.0–v1.2 installation
python3 tools/pack_q4bin.py --only-mtp --out-dir weights

# Single prompt with native blk.40 MTP speculative decoding (1D default, 4P/7T-8T hybrid, 2G hot-expert cache)
./qwen4 --model weights/model.q4bin --engram weights/model.engram \
  --mtp weights/model.mtp --mtp-drafts 1 \
  --pin-non-experts --pin-experts-gb 2 --no-think \
  -p "Explain ARM64 NEON DotProd in 3 sentences." -n 256

# Interactive multi-turn terminal chat (with MTP)
./qwen4 --model weights/model.q4bin --engram weights/model.engram \
  --mtp weights/model.mtp --pin-non-experts --pin-experts-gb 2 --chat

# Live Dashboard & Benchmark UI (http://127.0.0.1:8420 — auto-enables weights/model.mtp)
python3 dashboard/server.py --tag v1.3.0 --pin-non-experts --pin-experts-gb 2
```

---

## Credits & License

- **Authors:** Paul Lorenz & Gemini 4 Neon
- **Engine, Packer & Dashboard:** MIT License — see [LICENSE](LICENSE).
- **Model Weights:** `unsloth/Qwen4-35B-A3B-GGUF` (`UD-IQ2_XXS`), streamed directly from Hugging Face and subject to the upstream Qwen4 model license.
