#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

echo "============================================================"
echo "  qwen4-baremetal v1.1.0 — Bare-Metal C11 / ARM64 NEON"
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
    echo "        - weights/model.q4bin   (10.60 GiB, 128-byte aligned trunk)"
    echo "        - weights/model.engram  (10.73 GiB, SSD-streamed 20.5B Engram table)"
    echo "      Total disk space required: ~21.4 GiB (resumable if interrupted)."
    echo ""
    read -r -p "Download & pack weights now? [Y/n] " reply
    reply="${reply:-Y}"
    if [[ ! "$reply" =~ ^[Yy]$ ]]; then
        echo "Skipped weight download. Run later with:"
        echo "  python3 tools/pack_q4bin.py --out-dir weights"
        exit 0
    fi
    python3 tools/pack_q4bin.py --out-dir weights
else
    echo "[2/3] Found weights/model.q4bin and weights/model.engram."
fi

# 4. Auto-detect P-Cores & launch Dashboard UI
P_CORES="$(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null || echo 4)"
if [[ -z "$P_CORES" || "$P_CORES" -lt 1 ]]; then
    P_CORES=4
fi

EXTRA_ARGS=()
PIN_MODE=1
for arg in "$@"; do
    if [[ "$arg" == "--no-pin" ]]; then
        PIN_MODE=0
    else
        EXTRA_ARGS+=("$arg")
    fi
done

if [[ "$PIN_MODE" -eq 1 ]]; then
    EXTRA_ARGS+=("--pin-non-experts")
fi

echo "[3/3] Starting Live Dashboard on http://127.0.0.1:8420 (threads=$P_CORES, pin=$PIN_MODE)..."
echo "      Press Ctrl+C to stop."
exec python3 dashboard/server.py --tag v1.1.0 --threads "$P_CORES" "${EXTRA_ARGS[@]}"
