#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

echo "============================================================"
echo "  qwen4-baremetal v1.4.0 — Bare-Metal C11 / ARM64 NEON+I8MM"
echo "============================================================"

# 1. Verify platform & compiler
ARCH="$(uname -m)"
if [[ "$ARCH" != "arm64" ]]; then
    echo "Error: qwen4-baremetal requires an Apple Silicon (arm64) Mac (detected: $ARCH)."
    exit 1
fi

if ! command -v clang >/dev/null 2>&1; then
    echo "Error: clang not found. Install Apple Command Line Tools first:"
    echo "  xcode-select --install"
    exit 1
fi

if ! command -v python3 >/dev/null 2>&1; then
    echo "Error: python3 not found."
    exit 1
fi

# 2. Build engine natively for this Apple Silicon chip (M1/M2/M3/M4)
echo "[1/3] Building qwen4 natively with clang (-mcpu=native)..."
make all

# 3. Ensure packed model weights exist (streamed directly from Hugging Face)
if [[ ! -f "weights/model.q4bin" || ! -f "weights/model.engram" ]]; then
    echo ""
    echo "[2/3] Packed weights not found in ./weights/"
    echo "      This will stream Qwen4-35B-A3B (UD-IQ2_XXS) directly from Hugging Face into:"
    echo "        - weights/model.q4bin   (10.68 GiB, q4bin v2 16KB-aligned trunk)"
    echo "        - weights/model.engram  (10.73 GiB, SSD-streamed 20.5B Engram table)"
    echo "        - weights/model.mtp     (0.46 GiB, native blk.40 MTP speculative head)"
    echo "      Total disk space required: ~21.8 GiB (resumable if interrupted)."
    echo ""
    read -r -p "Download & pack weights now? [Y/n] " reply
    reply="${reply:-Y}"
    if [[ ! "$reply" =~ ^[Yy]$ ]]; then
        echo "Skipped weight download. Run later with:"
        echo "  python3 tools/pack_q4bin.py --with-mtp --out-dir weights"
        exit 0
    fi
    python3 tools/pack_q4bin.py --with-mtp --out-dir weights
else
    # Auto-upgrade legacy q4bin v1 weights locally (~30s, zero network download)
    NEEDS_V2="$(python3 -c 'import os, struct
for p in ("weights/model.q4bin", "weights/model.mtp"):
    if os.path.exists(p):
        with open(p, "rb") as f:
            _, ver = struct.unpack("<II", f.read(8))
            if ver == 1:
                print("1"); break
' 2>/dev/null || true)"
    if [[ "$NEEDS_V2" == "1" ]]; then
        echo "[2/3] Detected legacy q4bin v1 weights — upgrading locally to v2 (contiguous 16KB-aligned experts, ~30s, no download)..."
        python3 tools/pack_q4bin.py --upgrade-v2 --out-dir weights
    fi
    if [[ -f "weights/model.mtp" ]]; then
        echo "[2/3] Found v2 weights/model.q4bin, weights/model.engram, and weights/model.mtp (MTP Auto 1D<->3D enabled)."
    else
        echo "[2/3] Found v2 weights/model.q4bin and weights/model.engram."
        echo "      Tip: enable native MTP speculative decoding (464 MiB) with:"
        echo "        python3 tools/pack_q4bin.py --only-mtp --out-dir weights"
    fi
fi

# 4. Auto-detect Apple Silicon P+E cores & unified RAM, then launch Dashboard UI
P_CORES="$(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null || echo 4)"
E_CORES="$(sysctl -n hw.perflevel1.physicalcpu 2>/dev/null || echo 0)"
MEM_BYTES="$(sysctl -n hw.memsize 2>/dev/null || echo 17179869184)"
MEM_GB=$(( MEM_BYTES / 1073741824 ))

if [[ -z "$P_CORES" || "$P_CORES" -lt 1 ]]; then P_CORES=4; fi
if [[ -z "$E_CORES" ]]; then E_CORES=0; fi
PF_THREADS=$(( P_CORES + E_CORES ))
if [[ "$PF_THREADS" -gt 16 ]]; then PF_THREADS=16; fi
if [[ "$PF_THREADS" -lt "$P_CORES" ]]; then PF_THREADS=$P_CORES; fi

EXTRA_ARGS=()
PIN_MODE=1
HAS_EXP_PIN=0
HAS_PF_THREADS=0
for arg in "$@"; do
    if [[ "$arg" == "--no-pin" ]]; then
        PIN_MODE=0
    else
        if [[ "$arg" == "--pin-experts-gb" ]]; then HAS_EXP_PIN=1; fi
        if [[ "$arg" == "--prefill-threads" ]]; then HAS_PF_THREADS=1; fi
        EXTRA_ARGS+=("$arg")
    fi
done

if [[ "$PIN_MODE" -eq 1 ]]; then
    EXTRA_ARGS+=("--pin-non-experts")
    if [[ "$HAS_EXP_PIN" -eq 0 && "$MEM_GB" -ge 16 ]]; then
        EXTRA_ARGS+=("--pin-experts-gb" "2")
    fi
fi

if [[ "$HAS_PF_THREADS" -eq 0 ]]; then
    EXTRA_ARGS+=("--prefill-threads" "$PF_THREADS")
fi

echo "[3/3] Starting Live Dashboard on http://127.0.0.1:8420 (decode=${P_CORES}P, prefill=${PF_THREADS}T P+E, RAM=${MEM_GB}GB, pin=${PIN_MODE})..."
echo "      OpenAI-compatible API: http://127.0.0.1:8420/v1 (Prefix Caching + Auto-Compact ready)"
echo "      Press Ctrl+C to stop."
exec python3 dashboard/server.py --tag v1.4.0 --threads "$P_CORES" "${EXTRA_ARGS[@]}"
