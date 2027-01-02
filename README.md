# qwen4-baremetal (v1.4.0)

Zero-dependency, bare-metal **C11 + ARM64 NEON / ARMv8.6-I8MM (`vdotq_s32` / `vmmlaq_s32`) + pthreads** inference engine for **Qwen4-35B-A3B** (+ 20.5B Engram table = **55.5B total parameters**) on Apple Silicon Macs (M1 / M2 / M3 / M4) with **16 GB unified memory**.

No `llama.cpp`. No Apple Metal / Accelerate SDK. No pip or npm packages. Just pure C11, POSIX, `<arm_neon.h>`, and Python 3 stdlib.

---

## What's New in v1.4.0

- **ARMv8.6-I8MM (`vmmlaq_s32`) `2×2` & `2×4` GEMM Kernels:**
  - Hardware INT8 matrix-multiply tiles (32 MACs/instruction, automatic `vdotq_s32` fallback on Apple M1) for **`Q4_K`**, **`Q5_K`**, **`Q6_K`**, **`IQ2_XXS`**, and **`IQ2_XS`** — plus register-spill-free `Q5_K` unpacking and 8-accumulator `F32` router kernels.
  - Cuts `30× attn_qkv_gate (Q4_K)` verification latency by **-29%** (`16.6 → 11.8 ms`) and `30× ssm_out (Q6_K)` by **-20%** (`5.2 → 4.1 ms`).
- **`q4bin v2` — Contiguous 16 KB Page-Isolated Experts + Local Offline Upgrader:**
  - Interleaves each layer's routed experts as contiguous `[gate_e | up_e | down_e]` blocks aligned to Apple Silicon's **16 KB VM page size** (eliminating 3.3–5.8 GB disk seeks between `gate` and `down`), reducing cold expert fetches and hot-cache promotions to **1 sequential NVMe read, 1 `madvise`, and 1 `memcpy`**.
  - Packs all always-active non-expert weights sequentially at the front of `model.q4bin` — cutting cold startup load time to **~0.6–0.8 s**.
  - Existing `v1` weights upgrade locally in ~30 s with **zero network download** via `python3 tools/pack_q4bin.py --upgrade-v2 --out-dir weights` (triggered automatically by `./start.sh`).
- **Confidence-Gated Adaptive MTP (`1D ↔ 2D ↔ 3D`) + Lossless Pruned Draft `lm_head`:**
  - `--mtp-drafts auto` (now default) stays at fast `B=2` (`1D`) on uncertain tokens and dynamically chains to `B=3` (`2D`) or `B=4` (`3D`) when draft confidence is `≥ 92%` — pushing C11 Coding to **20.98 tok/s** and Reasoning (`<think>`) to **24.44 tok/s** (up to **33.2 tok/s peak**).
  - Frequency-pruned + context-augmented draft `lm_head` (`--mtp-vocab 98304`, auto-widening to full 248K vocab for non-Latin prompts) cuts 60% of draft `output.weight` traffic while remaining **100% lossless**.
  - Frequency-gated Fill-Once expert caching (`--exp-min-hits 3`) skips one-off warmup experts, boosting cache hit rate (`66.1% → 73.3%` on `neon_en`) and lowering avg RSS to **7.28 GiB**.
- **OpenAI-Compatible Local API + DeltaNet/PLE/KV Prefix Caching:**
  - Serves **`GET /v1/models`** and **`POST /v1/chat/completions`** (streaming SSE, non-streaming JSON, `stop` sequences, CORS, `cached_tokens` usage reporting) directly on `http://127.0.0.1:8420/v1` — ready for Continue, Cline, OpenCode, Open WebUI, or the `openai` Python SDK.
  - **100% bit-exact Prefix Caching** reuses live KV/DeltaNet state on multi-turn continuations (0 ms rewind) and restores a lazy 63 MiB parallel DeltaNet+PLE+MTP snapshot (~2 ms) across new chats sharing the same system/repo prompt — cutting repeated 700+ token prompt TTFT from **15.7 s down to < 1.7 s** (**9×–30× faster**).
- **Configurable `4K–32K` Context + `/compact` + Slash-Command Palette:**
  - Default context doubled to **`8192`** with live **`Ctx: 4K / 8K / 16K / 32K`** switching in the Dashboard (only ~29 MiB KV per 1K tokens thanks to 30 constant-memory DeltaNet layers + QSA sparse attention).
  - Manual **`/compact [focus]`** (chat input or `⚡ Compact` button) plus configurable **Auto-Compact threshold (`OFF / 70%–90%`)** summarizes the active conversation, resets KV/DeltaNet/PLE/MTP, and re-seeds cleanly via the engine's `SEED` command.
  - Interactive **`/` Slash-Command Palette** above the chat input (`/compact`, `/reset`, `/ctx`, `/mtp`, `/think`, `/nothink`, `/bench`) with live filtering and full keyboard navigation.

---

## Measured Progression (Fanless MacBook Air M2, 16 GB RAM)

Deterministic greedy (`temp=0`, `seed=42`, `max_tokens=1024`) benchmarks running **Qwen4-35B-A3B `UD-IQ2_XXS`** (`10.68 GiB` `q4bin v2` trunk + `10.73 GiB` SSD-streamed Engram + `0.46 GiB` `blk.40` MTP head, `2G` hot-expert cache):

| Benchmark Preset | `v1-baseline` | `v1.0.0` (`pin`) | `v1.2.0` (`4P/8T`) | `v1.3.0` (`MTP 1D`) | **`v1.4.0` (`I8MM + v2 + Auto MTP`)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Standard (NEON)** | 10.21 *(pf 3.1)* | 13.08 *(pf 7.4)* | 15.63 *(pf 39.3)* | 18.44 *(pk 25.1, pf 42.7)* | **20.94 tok/s** *(pk **33.2**, pf 42.0, TTFT **1.00s**)* |
| **Coding (C11)** | 8.55 *(pf 4.5)* | 12.57 *(pf 10.9)* | 13.19 *(pf 25.9)* | 17.30 *(pf 33.9, TTFT 1.42s)* | **20.98 tok/s** *(MTP **90.9%**, pf **42.8**, TTFT **1.12s**)* |
| **Reasoning (`<think>`)** | 9.00 *(pf 5.5)* | 13.30 *(pf 9.8)* | 13.88 *(pf 33.2)* | 18.36 *(MTP 96.3%, pf 31.4)* | **24.44 tok/s** *(MTP **98.1%**, pf **32.9**, TTFT **1.25s**)* |
| **Engram Facts** | 10.10 *(pf 5.1)* | 13.44 *(pf 10.2)* | 14.13 *(pf 26.4)* | 18.31 *(pf 30.4, TTFT 1.29s)* | **19.12 tok/s** *(pk **30.9**, pf **31.2**, RSS **7.05G**)* |
| **4-Preset Average** | 9.46 *(pf 4.6)* | 13.10 *(pf 9.6)* | 14.21 *(pf 31.2)* | 18.10 *(pf 34.6, TTFT 1.25s)* | **21.37 tok/s** *(pf **37.2**, TTFT **1.15s**, Ø MTP **85.9%**)* |

* **2.26× faster decode (+125.9%)** (`9.46` → **21.37 tok/s** average, up to **33.2 tok/s peak**) and **8.1× faster prefill** (`4.6` → **37.2 tok/s**, **8.5× faster TTFT** `9.81s → 1.15s`) vs. `v1-baseline`.
* **+18.1% faster decode** vs. `v1.3.0` (`18.10` → **21.37 tok/s**), with **+21.3%** on C11 Coding and **+33.1%** on Reasoning (`<think>`).
* **0 Swap, 7.28 GiB avg RSS** on 16 GB unified RAM (`7.05–7.66 GiB` across all 4 presets — lower than `v1.3.0`!).
* **Ultra-low-RAM mode** (`./start.sh --no-pin --no-mtp`): drops RSS to **~6.0 GiB**.
* **24–32+ GB Macs:** pass `--pin-experts-gb 4` up to `8.8` to pin most or all MoE experts in RAM.
* **Upgrading from `v1.0–v1.3`:** `./start.sh` detects `v1` weights automatically and upgrades `weights/model.q4bin` & `weights/model.mtp` locally in ~30 s (no re-download).

---

## Quickstart (3 Commands)

Requires macOS on Apple Silicon (M1–M4), Apple Command Line Tools (`xcode-select --install`), Python 3, and ~21.9 GiB free disk space for the model weights (`model.q4bin` + `model.engram` + `model.mtp`).

```bash
# Option A: Clone from GitHub
git clone https://github.com/realPJL/M2-Air-qwen4-baremetal.git
cd M2-Air-qwen4-baremetal
./start.sh

# Option B: From a release archive
tar -xzf qwen4-baremetal-v1.4.0.tar.gz
cd qwen4-baremetal-v1.4.0
./start.sh
```

`start.sh` compiles `./qwen4` natively for your Mac in ~1 second, streams & packs the `q4bin v2` trunk, Engram table, and `blk.40` MTP head directly from Hugging Face (resumable, no duplicate 21 GB copy), and starts both:
- **Live Dashboard & Chat UI:** `http://127.0.0.1:8420`
- **OpenAI-Compatible API:** `http://127.0.0.1:8420/v1` (model ID: `qwen4-35b-a3b-baremetal`)

---

## OpenAI-Compatible API Example

```bash
curl http://127.0.0.1:8420/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b-a3b-baremetal",
    "messages": [
      {"role": "system", "content": "You are a concise C11 systems engineer."},
      {"role": "user", "content": "Explain ARMv8.6 I8MM vmmlaq_s32 in 2 sentences."}
    ],
    "temperature": 0.0,
    "stream": true
  }'
```

---

## Architecture Highlights

- **`q4bin v2` Trunk (`10.68 GiB`) + `.mtp` Head (`0.46 GiB`)**: Contiguous sequential non-experts at file start (~0.6–0.8 s load) followed by 16 KB page-isolated `[gate_e | up_e | down_e]` routed experts preserving Unsloth's imatrix-calibrated `UD-IQ2_XXS` blocks with 0% re-quantization loss.
- **SSD-Streamed `.engram` Table (`10.73 GiB`, 20.5B Params)**: Uses `F_NOCACHE` + 4 KB-aligned `pread()` so random lookups from the 160M-row `IQ4_NL` Engram table never pollute macOS's page cache. Async persistent background prefetching (`B ≤ 4`) overlaps SSD reads behind Layer-0 compute.
- **ARMv8.6-I8MM (`vmmlaq_s32`) + 4-Row NEON DotProd Kernels**: `2×2` and `2×4` I8MM tiles (`Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ2_XXS`, `IQ2_XS`) with automatic Apple M1 DotProd fallback, pre-fused 7-bit sign LUTs, branchless `unpack_k4_scales()`, fused `hc_mix`, fused `gate+up` SwiGLU, single-barrier dynamic work-stealing MoE, and token-grouped batched MoE.
- **Phase-Aware Hybrid P+E Thread Pool**: Dual-channel `pthread` barrier isolates P-Cores during `B=1` decode and wakes E-Core helpers with dynamic work-stealing for Batched Prefill (`8T`), `B=2/3/4` Speculative Verification (`7T–8T`), and `lm_head` (`7T`).
- **Complete Qwen4-Exp (`qwen4_exp`) Math**:
  - 4-stream **Hyper-Connections** (`hc_count = 4`, `hc_low_rank = 256`)
  - **PLE / Engram** at Layer 1 (`blk.1`) with exact 64-bit multiplicative-XOR prime hashing, EOS window cutoff, signed-sqrt sigmoid gating, and dilated causal depthwise `conv1d` (`kernel=4, dilation=3`)
  - 30 **Gated DeltaNet** linear-attention layers (~60 MB constant FP32 state + parallel L2 checkpointing/rollback for speculative decoding & Prefix Caching)
  - 10 **Qwen Sparse Attention (QSA)** layers (2 KV heads, Partial RoPE `64/256`, Chunk-4 Indexer with top-512 block selection) + native **`blk.40` MTP** QSA+MoE drafter
  - Embedded **Pure-C Qwen Byte-Level BPE tokenizer** inside `model.q4bin`.

---

## Manual CLI & Build Usage

```bash
# Build & run unit/parity test suite (quant kernels, MTP verify+rollback, Prefix Caching)
make all
python3 tools/pack_q4bin.py --synthetic --out-dir /tmp/q4_test_synth
make test

# Pack full v2 weights + MTP head directly via HTTP streaming
python3 tools/pack_q4bin.py --with-mtp --out-dir weights

# Upgrade existing v1 weights locally (~30s, zero download)
python3 tools/pack_q4bin.py --upgrade-v2 --out-dir weights

# Single prompt with Adaptive MTP (1D<->3D), 8K context, 2G hot-expert cache
./qwen4 --model weights/model.q4bin --engram weights/model.engram \
  --mtp weights/model.mtp --mtp-drafts auto --ctx 8192 \
  --pin-non-experts --pin-experts-gb 2 --no-think \
  -p "Explain ARM64 NEON DotProd in 3 sentences." -n 256

# Live Dashboard, Slash Commands & OpenAI API (http://127.0.0.1:8420)
python3 dashboard/server.py --tag v1.4.0 --ctx 8192 --pin-non-experts --pin-experts-gb 2
```

---

## Credits & License

- **Authors:** Paul Lorenz & Gemini 4 Neon
- **Engine, Packer & Dashboard:** MIT License — see [LICENSE](LICENSE).
- **Model Weights:** `unsloth/Qwen4-35B-A3B-GGUF` (`UD-IQ2_XXS`), streamed directly from Hugging Face and subject to the upstream Qwen4 model license.
