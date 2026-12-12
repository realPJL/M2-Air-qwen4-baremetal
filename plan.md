I want to run the new Qwen4-35B model on this Mac (locally). No llama.cpp. No vendor SDK. Bare metal. Can you please help me write a custom engine (in C) for my MacBook Air M2 with 16 gigs of RAM?

Inspiration: https://x.com/redp314/status/2130027338125721705 and https://x.com/Kelvuz/status/2130328108414681262



Tech:

Pure C + NEON/DotProd/I8MM, Mixed 2–3 bit RAM trunk + SSD-streamed Engram, and custom .q4bin packer + bare-metal engine


1. Most Efficient Backend: Pure C11 + ARM64 NEON (DotProd / I8MM) + pthreads
Why: Generating tokens on a 3B-active MoE model is memory-bandwidth bound, not compute-bound, and each token dispatches 8 small 2048×512 experts across 40 layers (30 Gated DeltaNet + 10 Qwen Sparse Attention).
Pure C with <arm_neon.h> intrinsics (vdotq_s32 / vmmlaq_s32) + pthreads has zero Apple framework/SDK dependencies and avoids GPU command-buffer dispatch overhead across 40 tiny MoE layers.
(Note: Apple’s Metal GPU would only materially speed up long-prompt prefill, at the cost of using Apple’s Metal SDK/Obj-C. Keeping our matmul dispatch modular lets us stay 100% bare-metal CPU first.)


2. Fastest & Most Efficient 16 GB Memory Strategy: Mixed ~2–3 Bit Trunk in RAM + SSD-Streamed Engram

Qwen4-35B-A3B has two distinct weight pools: the 35B MoE trunk and the ~20.5B Engram (per_layer_token_embd) n-gram lookup table.

Fastest path (~10–12 GB RAM + ~11.5 GB SSD): Keep the entire quantized MoE trunk in RAM (with 4-bit/FP16 on sensitive attention, Gated DeltaNet, routers, norms, and shared experts, and 2-bit/2.5-bit on the 256 routed experts) while streaming the 4-bit Engram table directly from NVMe SSD via pread() / F_NOCACHE.
Why it’s fastest: Each token only reads a few KB of hashed n-gram rows from the Engram table on SSD (which we can prefetch during layers 0–1!), while all 320 active routed expert slices per token hit RAM at full memory bandwidth instead of stalling on SSD reads.

3. Most Optimal Weight Strategy: Download a Calibrated Dynamic Quant & Repack to Our Custom .q4bin Format
Why not download the full ~114 GB BF16 checkpoint? Even if you clear space, naive 2–3 bit quantization from BF16 without an importance matrix (imatrix) degrades MoE routing and quality noticeably.
Best approach: Use hf to pull an already-calibrated dynamic quant (e.g., from unsloth/Qwen4-35B-A3B-GGUF — specifically a 2-bit/3-bit quant like UD-IQ2/Q3 that fits in 16 GB RAM, plus the Engram table — ~22–26 GB total, fitting easily in your 43 GiB free), and write our own zero-dependency C/Python unpacker that reads the raw file format and packs it into our own 64-byte cache-aligned bare-metal .q4bin + .engram files (no llama.cpp code or runtime at all).
