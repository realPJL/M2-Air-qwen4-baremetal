#!/usr/bin/env python3
"""
pack_q4bin.py — Zero-dependency HTTP-streaming (or local) GGUF -> .q4bin + .engram packer
for Qwen4-35B-A3B bare-metal C/NEON engine on Apple M2.

Features:
  - Streams directly from Hugging Face via HTTP Range requests (never needs 2x disk space!)
  - Automatically skips blk.40.* (MTP head) saving ~485 MB RAM & SSD
  - Preserves exact imatrix-calibrated GGML quant blocks (0% double-quantization loss)
  - 128-byte cache-line alignment (Apple M2) for every tensor and every MoE expert slice
  - Pre-resolves BPE merges into (left_id, right_id, merged_id) integer triples for fast C load
  - Resumable chunked streaming via .pack_state.json
  - Also supports local GGUF shards (--local-shard1 / --local-shard2) and --synthetic mini-model
"""

import argparse
import json
import math
import os
import struct
import sys
import time
import urllib.request
import urllib.error
from concurrent.futures import ThreadPoolExecutor

Q4BIN_MAGIC       = 0x4E423451  # "Q4BN"
Q4BIN_VERSION     = 2           # v2: contiguous 16KB-page-aligned [gate|up|down] experts
Q4BIN_HEADER_SIZE = 4096
Q4BIN_ALIGN       = 128
Q4BIN_PAGE_ALIGN  = 16384       # Apple Silicon 16 KB VM page size (page-isolated experts)

Q4ENG_MAGIC       = 0x47453451  # "Q4EG"
Q4ENG_VERSION     = 1
Q4ENG_HEADER_SIZE = 4096
Q4MTP_MAGIC       = 0x544D3451  # "Q4MT"
Q4MTP_VERSION     = 2           # v2: contiguous 16KB-page-aligned [gate|up|down] experts
QTOK_MAGIC        = 0x4B4F5451  # "QTOK"

Q4_MAX_LAYERS     = 64
Q4_MAX_PLE_NGRAM  = 8
Q4_MAX_PLE_HEADS  = 32

# Parallel HTTP Range fetching: single-stream HF CDN throughput is ~1-3 MB/s,
# but N concurrent Range streams measure ~5.6 MB/s aggregate on this machine.
# Sub-ranges are fetched fully into memory by workers (bounded to N+1 alive),
# then the callback is fed IN ORDER from the main thread (cb is never called
# concurrently, so sequential file writes stay correct).
Q4_PARALLEL_STREAMS = 8
Q4_STREAM_CHUNK     = 32 * 1024 * 1024
Q4_PARALLEL_MIN     = 16 * 1024 * 1024  # only parallelize ranges >= this size

# Map GGML type ID -> (q4_dtype_id, name, block_elems, block_bytes)
GGML_TO_Q4 = {
    0:  (0,  "F32",     1,   4),
    1:  (1,  "F16",     1,   2),
    30: (2,  "BF16",    1,   2),
    8:  (3,  "Q8_0",    32,  34),
    12: (4,  "Q4_K",    256, 144),
    13: (5,  "Q5_K",    256, 176),
    14: (6,  "Q6_K",    256, 210),
    20: (7,  "IQ4_NL",  32,  18),
    16: (8,  "IQ2_XXS", 256, 66),
    17: (9,  "IQ2_XS",  256, 74),
    22: (10, "IQ2_S",   256, 82),
    18: (11, "IQ3_XXS", 256, 98),
    21: (12, "IQ3_S",   256, 110),
}

DEFAULT_REPO   = "unsloth/Qwen4-35B-A3B-GGUF"
DEFAULT_QUANT  = "UD-IQ2_XXS"

def align_up(x, a=Q4BIN_ALIGN):
    return (x + a - 1) & ~(a - 1)

def format_bytes(n):
    if n >= 1024**3:
        return f"{n / (1024**3):.2f} GiB"
    if n >= 1024**2:
        return f"{n / (1024**2):.1f} MiB"
    return f"{n / 1024:.1f} KiB"

# ---------------------------------------------------------------------------
# Binary header serializers matching include/q4_format.h byte-for-byte
# ---------------------------------------------------------------------------

def pack_hparams(hp):
    # Matches struct q4_hparams in include/q4_format.h
    buf = bytearray()
    u32_fields = [
        "vocab_size", "hidden_size", "n_layers", "hc_count", "hc_low_rank",
        "n_heads", "n_kv_heads", "head_dim", "rope_dim", "full_attn_interval",
        "indexer_n_heads", "indexer_head_dim", "indexer_top_k", "indexer_compress",
        "ssm_conv_kernel", "ssm_inner_size", "ssm_state_size", "ssm_n_k_heads", "ssm_n_v_heads",
        "n_experts", "n_experts_used", "moe_ff_size", "shared_ff_size",
        "ple_layer", "ple_ngram_size", "ple_heads_per_ngram", "ple_n_heads",
        "ple_head_dim", "ple_conv_kernel", "ple_eos_token_id", "ple_image_token_id",
        "bos_token_id", "eos_token_id", "eot_token_id", "max_context",
    ]
    for k in u32_fields:
        buf += struct.pack("<I", int(hp[k]))
    buf += struct.pack("<ff", float(hp["rms_norm_eps"]), float(hp["rope_theta"]))
    # uint8_t is_recurrent[64] -> offset 35*4 + 8 = 148, +64 = 212
    rec = bytes(int(hp["is_recurrent"][i]) if i < len(hp["is_recurrent"]) else 0 for i in range(Q4_MAX_LAYERS))
    buf += rec
    # Padding to 8-byte alignment for uint64_t ple_multipliers[8]: 212 -> 216 (4 bytes pad)
    pad = (8 - (len(buf) % 8)) % 8
    buf += b"\x00" * pad
    for i in range(Q4_MAX_PLE_NGRAM):
        v = hp["ple_multipliers"][i] if i < len(hp["ple_multipliers"]) else 0
        buf += struct.pack("<Q", int(v))
    for i in range(Q4_MAX_PLE_HEADS):
        v = hp["ple_head_vocab"][i] if i < len(hp["ple_head_vocab"]) else 0
        buf += struct.pack("<I", int(v))
    for i in range(Q4_MAX_PLE_HEADS):
        v = hp["ple_head_offsets"][i] if i < len(hp["ple_head_offsets"]) else 0
        buf += struct.pack("<I", int(v))
    return bytes(buf)

def pack_q4bin_header(n_tensors, tok_off, tok_sz, dir_off, dir_sz, data_off, file_sz, hp, magic=Q4BIN_MAGIC, version=Q4BIN_VERSION):
    hdr = struct.pack(
        "<IIIIQQQQQQ",
        magic, version, n_tensors, 0,
        tok_off, tok_sz, dir_off, dir_sz, data_off, file_sz,
    )
    hdr += pack_hparams(hp)
    assert len(hdr) <= Q4BIN_HEADER_SIZE, f"Header too big: {len(hdr)}"
    return hdr + b"\x00" * (Q4BIN_HEADER_SIZE - len(hdr))

def pack_tensor_entry(name, dtype, dims, offset, nbytes, expert_stride=0, slice_bytes=0):
    nb = name.encode("utf-8")
    assert len(nb) < 56, f"Tensor name too long: {name}"
    name_padded = nb + b"\x00" * (56 - len(nb))
    d4 = list(dims) + [1] * (4 - len(dims))
    entry = struct.pack(
        "<56sIIQQQQQQQQ",
        name_padded, dtype, len(dims),
        d4[0], d4[1], d4[2], d4[3],
        offset, nbytes, expert_stride, slice_bytes
    )
    assert len(entry) == 128
    return entry

def assign_v2_offsets(tensors, data_offset):
    """
    Assign q4bin v2 offsets:
      1. Hot non-expert tensors packed contiguously first (128B aligned, fast startup pread)
      2. token_embd.weight next (128B aligned)
      3. Per-layer 3D routed experts interleaved as 16KB-page-aligned [gate_e | up_e | down_e]
         so every cold expert fetch is ONE sequential NVMe DMA read & ONE MADV_WILLNEED!
    Mutates each tensor dict with dst_offset, dst_nbytes, raw_exp_bytes, expert_stride, slice_bytes.
    Returns (dir_bytes, file_size).
    """
    hot_non_exp = []
    cold_embd = []
    exp_by_layer = {}

    for t in tensors:
        if len(t["dims"]) == 3 and t["name"].startswith("blk."):
            il = int(t["name"].split(".")[1])
            exp_by_layer.setdefault(il, []).append(t)
        elif t["name"] == "token_embd.weight":
            cold_embd.append(t)
        else:
            hot_non_exp.append(t)

    cur_off = align_up(data_offset, Q4BIN_ALIGN)
    for t in hot_non_exp + cold_embd:
        cur_off = align_up(cur_off, Q4BIN_ALIGN)
        t["dst_offset"] = cur_off
        t["raw_exp_bytes"] = 0
        t["expert_stride"] = 0
        t["slice_bytes"] = 0
        t["dst_nbytes"] = t["nbytes"]
        cur_off += t["dst_nbytes"]

    for il in sorted(exp_by_layer.keys()):
        by_role = {}
        for t in exp_by_layer[il]:
            if t["name"].endswith(".ffn_gate_exps.weight"):
                by_role["gate"] = t
            elif t["name"].endswith(".ffn_up_exps.weight"):
                by_role["up"] = t
            elif t["name"].endswith(".ffn_down_exps.weight"):
                by_role["down"] = t
            else:
                raise RuntimeError(f"Unexpected 3D expert tensor: {t['name']}")
        tg, tu, td = by_role["gate"], by_role["up"], by_role["down"]
        n_exp = tg["dims"][2]
        assert tu["dims"][2] == n_exp and td["dims"][2] == n_exp

        for t in (tg, tu, td):
            row_b = (t["dims"][0] // t["blk_elems"]) * t["blk_bytes"]
            raw_exp_b = row_b * t["dims"][1]
            t["raw_exp_bytes"] = raw_exp_b
            t["slice_bytes"] = align_up(raw_exp_b, Q4BIN_ALIGN)

        sg, su, sd = tg["slice_bytes"], tu["slice_bytes"], td["slice_bytes"]
        full_stride = align_up(sg + su + sd, Q4BIN_PAGE_ALIGN)
        layer_base = align_up(cur_off, Q4BIN_PAGE_ALIGN)

        tg["dst_offset"] = layer_base
        tu["dst_offset"] = layer_base + sg
        td["dst_offset"] = layer_base + sg + su

        tg["expert_stride"] = full_stride
        tu["expert_stride"] = full_stride
        td["expert_stride"] = full_stride

        tg["dst_nbytes"] = full_stride * n_exp
        tu["dst_nbytes"] = 0
        td["dst_nbytes"] = 0

        cur_off = layer_base + full_stride * n_exp

    dir_bytes = bytearray()
    for t in tensors:
        dir_bytes += pack_tensor_entry(
            t["name"], t["q4_type"], t["dims"],
            t["dst_offset"], t["dst_nbytes"], t["expert_stride"], t["slice_bytes"]
        )
    file_size = align_up(cur_off, Q4BIN_PAGE_ALIGN)
    return bytes(dir_bytes), file_size

def stream_write_tensor_v2(src, out_f, t, progress_cb):
    """Stream a single tensor (possibly > max_chunk) directly into its v2 destination."""
    if t["expert_stride"] > 0:
        re = t["raw_exp_bytes"]
        stride = t["expert_stride"]
        n_exp = t["dims"][2]
        buf = bytearray()
        e_idx = 0
        def write_cb(chunk):
            nonlocal e_idx
            buf.extend(chunk)
            progress_cb(len(chunk))
            while e_idx < n_exp and len(buf) >= re:
                out_f.seek(t["dst_offset"] + e_idx * stride)
                out_f.write(memoryview(buf)[:re])
                del buf[:re]
                e_idx += 1
        src.stream_range(t["abs_offset"], t["nbytes"], write_cb)
        assert e_idx == n_exp and len(buf) == 0
    else:
        out_f.seek(t["dst_offset"])
        def write_cb(chunk):
            out_f.write(chunk)
            progress_cb(len(chunk))
        src.stream_range(t["abs_offset"], t["nbytes"], write_cb)

def pack_engram_header(dtype, row_dim, row_bytes, n_rows, data_offset, file_size):
    hdr = struct.pack(
        "<IIIIIIQQQ",
        Q4ENG_MAGIC, Q4ENG_VERSION, dtype, row_dim, row_bytes, 0,
        n_rows, data_offset, file_size,
    )
    assert len(hdr) <= Q4ENG_HEADER_SIZE
    return hdr + b"\x00" * (Q4ENG_HEADER_SIZE - len(hdr))

def pack_tokenizer_blob(tokens, token_types, merges):
    """
    Layout:
      q4_tok_header_t (16 bytes)
      uint32_t offsets[n_vocab]     (byte offset in string arena)
      uint16_t lengths[n_vocab]     (byte length of token string)
      uint8_t  types[n_vocab]       (GGUF token_type: 1=normal, 3=control, 6=byte, etc.)
      padding to 4 bytes
      q4_tok_merge_t merges[n_merges]  (left_id, right_id, merged_id)
      char arena[vocab_bytes]
    """
    tok_to_id = {}
    arena = bytearray()
    offsets = []
    lengths = []
    for idx, tok in enumerate(tokens):
        tb = tok.encode("utf-8") if isinstance(tok, str) else tok
        tok_to_id[tok] = idx
        offsets.append(len(arena))
        lengths.append(len(tb))
        arena.extend(tb)

    resolved_merges = []
    for m in merges:
        parts = m.split(" ")
        if len(parts) != 2:
            continue
        a, b = parts[0], parts[1]
        ab = a + b
        ia = tok_to_id.get(a)
        ib = tok_to_id.get(b)
        iab = tok_to_id.get(ab)
        if ia is not None and ib is not None and iab is not None:
            resolved_merges.append((ia, ib, iab))

    n_vocab = len(tokens)
    n_merges = len(resolved_merges)
    out = bytearray()
    out += struct.pack("<IIII", QTOK_MAGIC, n_vocab, n_merges, len(arena))
    out += struct.pack(f"<{n_vocab}I", *offsets)
    out += struct.pack(f"<{n_vocab}H", *lengths)
    out += bytes(int(token_types[i]) if i < len(token_types) else 1 for i in range(n_vocab))
    pad = (4 - (len(out) % 4)) % 4
    out += b"\x00" * pad
    for ia, ib, iab in resolved_merges:
        out += struct.pack("<III", ia, ib, iab)
    out += arena
    return bytes(out)

# ---------------------------------------------------------------------------
# Byte source abstraction: HTTP Range streaming OR Local file
# ---------------------------------------------------------------------------

class HTTPByteSource:
    def __init__(self, url, hf_token=None):
        self.url = url
        self.hf_token = hf_token or os.environ.get("HF_TOKEN")
        self.resolved_url = url
        self.size = None
        self._resolve()

    def _headers(self, extra=None):
        h = {"User-Agent": "qwen4-baremetal-packer/1.0"}
        if self.hf_token:
            h["Authorization"] = f"Bearer {self.hf_token}"
        if extra:
            h.update(extra)
        return h

    def _resolve(self):
        req = urllib.request.Request(self.url, headers=self._headers({"Range": "bytes=0-0"}))
        with urllib.request.urlopen(req, timeout=30) as resp:
            self.resolved_url = resp.geturl()
            cr = resp.headers.get("Content-Range", "")
            if "/" in cr:
                self.size = int(cr.split("/")[-1])
            else:
                cl = resp.headers.get("Content-Length")
                self.size = int(cl) if cl else 0

    def read_range(self, start, length, retries=6):
        end = start + length - 1
        for attempt in range(retries):
            try:
                req = urllib.request.Request(
                    self.resolved_url,
                    headers=self._headers({"Range": f"bytes={start}-{end}"}),
                )
                with urllib.request.urlopen(req, timeout=60) as resp:
                    data = resp.read()
                    if len(data) != length:
                        raise IOError(f"Short read: got {len(data)}, expected {length}")
                    return data
            except Exception as e:
                if attempt == retries - 1:
                    raise
                wait = min(2 ** attempt, 16)
                print(f"\n  [retry {attempt+1}/{retries}] range {start}-{end} error: {e}; sleeping {wait}s...", file=sys.stderr)
                time.sleep(wait)
                if attempt >= 2:
                    self._resolve()

    def _fetch_range(self, start, length, retries=6):
        """Fetch one range fully into memory with read_range-style retry/backoff."""
        end = start + length - 1
        for attempt in range(retries):
            try:
                req = urllib.request.Request(
                    self.resolved_url,
                    headers=self._headers({"Range": f"bytes={start}-{end}"}),
                )
                with urllib.request.urlopen(req, timeout=120) as resp:
                    data = resp.read()
                    if len(data) != length:
                        raise IOError(f"Short read: got {len(data)}, expected {length}")
                    return data
            except Exception as e:
                if attempt == retries - 1:
                    raise
                wait = min(2 ** attempt, 16)
                print(f"\n  [retry {attempt+1}/{retries}] range {start}-{end} error: {e}; sleeping {wait}s...", file=sys.stderr)
                time.sleep(wait)
                if attempt >= 2:
                    self._resolve()

    def stream_range(self, start, length, cb, buf_size=4 * 1024 * 1024, retries=6):
        if length >= Q4_PARALLEL_MIN:
            self._stream_range_parallel(start, length, cb, retries=retries)
            return
        done = 0
        while done < length:
            cur_start = start + done
            cur_end = start + length - 1
            for attempt in range(retries):
                try:
                    req = urllib.request.Request(
                        self.resolved_url,
                        headers=self._headers({"Range": f"bytes={cur_start}-{cur_end}"}),
                    )
                    with urllib.request.urlopen(req, timeout=120) as resp:
                        while done < length:
                            chunk = resp.read(min(buf_size, length - done))
                            if not chunk:
                                raise IOError("Unexpected EOF during stream")
                            cb(chunk)
                            done += len(chunk)
                    break
                except Exception as e:
                    if attempt == retries - 1:
                        raise
                    wait = min(2 ** attempt, 16)
                    print(f"\n  [stream retry {attempt+1}/{retries}] at +{done}/{length}: {e}; sleeping {wait}s...", file=sys.stderr)
                    time.sleep(wait)
                    if attempt >= 2:
                        self._resolve()

    def _stream_range_parallel(self, start, length, cb, retries=6):
        """Parallel Range fetch with ordered, in-order cb delivery.

        Splits [start, start+length) into Q4_STREAM_CHUNK sub-ranges, up to
        Q4_PARALLEL_STREAMS concurrent fetchers, each pulling one sub-range into
        memory (<= Q4_STREAM_CHUNK). The callback is only ever invoked from this
        thread, in ascending sub-range order, so sequential writes remain correct.
        At most Q4_PARALLEL_STREAMS + 1 sub-range buffers are alive at once.
        """
        n_chunks = (length + Q4_STREAM_CHUNK - 1) // Q4_STREAM_CHUNK
        window = Q4_PARALLEL_STREAMS + 1

        def sub(i):
            s = start + i * Q4_STREAM_CHUNK
            n = min(Q4_STREAM_CHUNK, start + length - s)
            return s, n

        with ThreadPoolExecutor(max_workers=Q4_PARALLEL_STREAMS) as pool:
            in_flight = {}

            def submit(i):
                s, n = sub(i)
                return pool.submit(self._fetch_range, s, n, retries)

            for i in range(min(window, n_chunks)):
                in_flight[i] = submit(i)

            nxt = 0
            nxt_submit = min(window, n_chunks)
            try:
                while nxt < n_chunks:
                    fut = in_flight.pop(nxt)
                    cb(fut.result())
                    nxt += 1
                    if nxt_submit < n_chunks:
                        in_flight[nxt_submit] = submit(nxt_submit)
                        nxt_submit += 1
            except BaseException:
                # Fail loudly: propagate, never skip a missing sub-range.
                for f in in_flight.values():
                    f.cancel()
                raise


class LocalByteSource:
    def __init__(self, path):
        self.path = path
        self.size = os.path.getsize(path)
        self.f = open(path, "rb")

    def read_range(self, start, length):
        self.f.seek(start)
        data = self.f.read(length)
        if len(data) != length:
            raise IOError(f"Short local read: {len(data)} != {length}")
        return data

    def stream_range(self, start, length, cb, buf_size=8 * 1024 * 1024):
        self.f.seek(start)
        rem = length
        while rem > 0:
            chunk = self.f.read(min(buf_size, rem))
            if not chunk:
                raise IOError("Unexpected local EOF")
            cb(chunk)
            rem -= len(chunk)

# ---------------------------------------------------------------------------
# GGUF Header Parser (works over HTTPByteSource or LocalByteSource)
# ---------------------------------------------------------------------------

class BufferedSourceReader:
    def __init__(self, src, chunk_size=16 * 1024 * 1024):
        self.src = src
        self.chunk_size = chunk_size
        self.buf = bytearray()
        self.pos = 0
        self.base = 0  # absolute file offset of buf[0]

    def ensure(self, n):
        while len(self.buf) - self.pos < n:
            # Drop already-consumed bytes before growing the buffer
            if self.pos >= self.chunk_size:
                del self.buf[:self.pos]
                self.base += self.pos
                self.pos = 0
            start = self.base + len(self.buf)
            to_read = min(self.chunk_size, self.src.size - start)
            if to_read <= 0:
                raise EOFError("EOF reading GGUF header")
            self.buf.extend(self.src.read_range(start, to_read))

    def read(self, n):
        self.ensure(n)
        out = bytes(self.buf[self.pos:self.pos + n])
        self.pos += n
        return out

    def unpack(self, fmt):
        sz = struct.calcsize(fmt)
        return struct.unpack(fmt, self.read(sz))

    def read_str(self):
        (n,) = self.unpack("<Q")
        return self.read(n).decode("utf-8", errors="replace")

    def read_val(self, vtype):
        fixed = {
            0: (1, "<B"), 1: (1, "<b"), 2: (2, "<H"), 3: (2, "<h"),
            4: (4, "<I"), 5: (4, "<i"), 6: (4, "<f"), 7: (1, "<?"),
            10: (8, "<Q"), 11: (8, "<q"), 12: (8, "<d"),
        }
        if vtype in fixed:
            sz, fmt = fixed[vtype]
            return struct.unpack(fmt, self.read(sz))[0]
        if vtype == 8:
            return self.read_str()
        if vtype == 9:
            arr_type, arr_len = self.unpack("<IQ")
            if arr_type in fixed:
                sz, fmt = fixed[arr_type]
                raw = self.read(sz * arr_len)
                return list(struct.unpack(f"<{arr_len}{fmt[1]}", raw))
            if arr_type == 8:
                return [self.read_str() for _ in range(arr_len)]
            return [self.read_val(arr_type) for _ in range(arr_len)]
        raise ValueError(f"Unknown GGUF value type {vtype}")

def parse_gguf_header(src):
    r = BufferedSourceReader(src)
    magic = r.read(4)
    if magic != b"GGUF":
        raise ValueError(f"Not a GGUF file: {magic!r}")
    version, n_tensors, n_kv = r.unpack("<IQQ")
    kv = {}
    for _ in range(n_kv):
        k = r.read_str()
        (vtype,) = r.unpack("<I")
        kv[k] = r.read_val(vtype)

    alignment = int(kv.get("general.alignment", 32))
    tensors = []
    for _ in range(n_tensors):
        name = r.read_str()
        (ndims,) = r.unpack("<I")
        dims = list(r.unpack(f"<{ndims}Q"))
        ggml_type, rel_offset = r.unpack("<IQ")
        if ggml_type not in GGML_TO_Q4:
            raise ValueError(f"Unsupported GGML type {ggml_type} for tensor {name}")
        q4_type, tname, blk_elems, blk_bytes = GGML_TO_Q4[ggml_type]
        elems = 1
        for d in dims:
            elems *= d
        nbytes = (elems // blk_elems) * blk_bytes
        tensors.append({
            "name": name,
            "dims": dims,
            "ggml_type": ggml_type,
            "q4_type": q4_type,
            "type_name": tname,
            "blk_elems": blk_elems,
            "blk_bytes": blk_bytes,
            "rel_offset": rel_offset,
            "nbytes": nbytes,
        })

    data_offset = align_up(r.pos, alignment)
    for t in tensors:
        t["abs_offset"] = data_offset + t["rel_offset"]
    return kv, tensors, data_offset

_GiB = 1024 * 1024 * 1024
_HALF_GiB = _GiB // 2

def progress_milestone(completed, total, label, state):
    """Throttled progress print: at most every ~2s or every 512 MiB of bytes.

    state is a dict shared across calls holding the last-print timestamp and
    byte count.
    """
    now = time.time()
    if (now - state.get("t", 0.0) < 2.0) and (completed - state.get("b", 0) < _HALF_GiB):
        return
    state["t"] = now
    state["b"] = completed
    if total <= 0:
        return
    pct = 100.0 * completed / total
    print(f"      {label} packed {completed / _GiB:.1f} / {total / _GiB:.1f} GiB ({pct:.0f}%)", flush=True)


def extract_hparams(kv):
    n_layers = int(kv["qwen4exp.block_count"]) - int(kv.get("qwen4exp.nextn_predict_layers", 0))
    rec_raw = kv.get("qwen4exp.attention.recurrent_layers", [])
    is_rec = [1 if rec_raw[i] else 0 for i in range(n_layers)]
    ple_layers = kv.get("qwen4exp.ple.layers", [1])
    ngram_size = int(kv.get("qwen4exp.ple.ngram_size", 3))
    heads_per_ngram = int(kv.get("qwen4exp.ple.heads_per_ngram", 8))
    return {
        "vocab_size": len(kv["tokenizer.ggml.tokens"]),
        "hidden_size": int(kv["qwen4exp.embedding_length"]),
        "n_layers": n_layers,
        "hc_count": int(kv["qwen4exp.hyper_connection.count"]),
        "hc_low_rank": int(kv["qwen4exp.hyper_connection.low_rank"]),
        "n_heads": int(kv["qwen4exp.attention.head_count"]),
        "n_kv_heads": int(kv["qwen4exp.attention.head_count_kv"]),
        "head_dim": int(kv["qwen4exp.attention.key_length"]),
        "rope_dim": int(kv["qwen4exp.rope.dimension_count"]),
        "full_attn_interval": int(kv.get("qwen4exp.full_attention_interval", 4)),
        "indexer_n_heads": int(kv["qwen4exp.attention.indexer.head_count"]),
        "indexer_head_dim": int(kv["qwen4exp.attention.indexer.key_length"]),
        "indexer_top_k": int(kv["qwen4exp.attention.indexer.top_k"]),
        "indexer_compress": int(max(kv.get("qwen4exp.attention.compress_ratios", [4]))),
        "ssm_conv_kernel": int(kv["qwen4exp.ssm.conv_kernel"]),
        "ssm_inner_size": int(kv["qwen4exp.ssm.inner_size"]),
        "ssm_state_size": int(kv["qwen4exp.ssm.state_size"]),
        "ssm_n_k_heads": int(kv["qwen4exp.ssm.group_count"]),
        "ssm_n_v_heads": int(kv["qwen4exp.ssm.time_step_rank"]),
        "n_experts": int(kv["qwen4exp.expert_count"]),
        "n_experts_used": int(kv["qwen4exp.expert_used_count"]),
        "moe_ff_size": int(kv["qwen4exp.expert_feed_forward_length"]),
        "shared_ff_size": int(kv["qwen4exp.expert_shared_feed_forward_length"]),
        "ple_layer": int(ple_layers[0]) if ple_layers else 1,
        "ple_ngram_size": ngram_size,
        "ple_heads_per_ngram": heads_per_ngram,
        "ple_n_heads": (ngram_size - 1) * heads_per_ngram,
        "ple_head_dim": int(kv["qwen4exp.embedding_length_per_layer_input"]),
        "ple_conv_kernel": int(kv["qwen4exp.ple.conv_kernel"]),
        "ple_eos_token_id": int(kv["qwen4exp.ple.eos_token_id"]),
        "ple_image_token_id": int(kv.get("qwen4exp.ple.image_token_id", 248056)),
        "bos_token_id": int(kv.get("tokenizer.ggml.bos_token_id", 248044)),
        "eos_token_id": 248046,  # <|im_end|>
        "eot_token_id": int(kv.get("tokenizer.ggml.eos_token_id", 248044)),
        "max_context": int(kv.get("qwen4exp.context_length", 1048576)),
        "rms_norm_eps": float(kv.get("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6)),
        "rope_theta": float(kv.get("qwen4exp.rope.freq_base", 10000000.0)),
        "is_recurrent": is_rec,
        "ple_multipliers": [int(x) for x in kv.get("qwen4exp.ple.layer_multipliers", [])],
        "ple_head_vocab": [int(x) for x in kv.get("qwen4exp.ple.head_vocab_sizes", [])],
        "ple_head_offsets": [int(x) for x in kv.get("qwen4exp.ple.head_offsets", [])],
    }

# ---------------------------------------------------------------------------
# Packing pipeline (Trunk -> model.q4bin, Engram -> model.engram)
# ---------------------------------------------------------------------------

def pack_trunk(src, out_path, state_path, skip_mtp=True, dry_run=False, max_range_mb=64, parsed=None):
    if parsed is None:
        print(f"[1/2] Parsing GGUF header for trunk ({format_bytes(src.size)})...")
        parsed = parse_gguf_header(src)
    kv, all_tensors, _ = parsed
    hp = extract_hparams(kv)
    n_layers = hp["n_layers"]

    # Filter out MTP layer (blk.40.* or >= n_layers)
    tensors = []
    skipped_bytes = 0
    for t in all_tensors:
        name = t["name"]
        if skip_mtp and name.startswith("blk."):
            layer_idx = int(name.split(".")[1])
            if layer_idx >= n_layers:
                skipped_bytes += t["nbytes"]
                continue
        tensors.append(t)

    # Sort by source offset so HTTP streaming is strictly sequential!
    tensors.sort(key=lambda t: t["abs_offset"])

    print(f"      Keeping {len(tensors)}/{len(all_tensors)} tensors (skipped MTP: {format_bytes(skipped_bytes)})")
    print(f"      Model: {hp['n_layers']} layers, dim={hp['hidden_size']}, hc={hp['hc_count']}, experts={hp['n_experts']}x{hp['moe_ff_size']}, vocab={hp['vocab_size']}")

    print("      Building pre-resolved BPE tokenizer table...")
    tok_blob = pack_tokenizer_blob(
        kv["tokenizer.ggml.tokens"],
        kv.get("tokenizer.ggml.token_type", []),
        kv.get("tokenizer.ggml.merges", []),
    )
    print(f"      Tokenizer blob: {format_bytes(len(tok_blob))}")

    tok_offset = Q4BIN_HEADER_SIZE
    dir_offset = align_up(tok_offset + len(tok_blob))
    dir_size = len(tensors) * 128
    data_offset = align_up(dir_offset + dir_size)

    # Assign q4bin v2 offsets (contiguous hot non-experts + 16KB-page-aligned [gate|up|down] experts)
    dir_bytes, file_size = assign_v2_offsets(tensors, data_offset)
    print(f"      Output {out_path} (q4bin v2): {format_bytes(file_size)} ({file_size:,} bytes)")
    if dry_run:
        return

    # Load resumable state
    state = {}
    if os.path.exists(state_path):
        with open(state_path, "r") as f:
            state = json.load(f)
    done_set = set(state.get("trunk_done", []))

    mode = "r+b" if os.path.exists(out_path) and done_set else "wb"
    if mode == "wb":
        done_set = set()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    out_f = open(out_path, mode)
    prog_state = {"t": 0.0, "b": 0}
    try:
        # Write header, tokenizer, and directory
        hdr = pack_q4bin_header(len(tensors), tok_offset, len(tok_blob), dir_offset, dir_size, data_offset, file_size, hp)
        out_f.seek(0)
        out_f.write(hdr)
        out_f.seek(tok_offset)
        out_f.write(tok_blob)
        out_f.seek(dir_offset)
        out_f.write(dir_bytes)
        out_f.flush()

        # Group pending tensors into coalesced HTTP ranges (<= max_range_mb each, contiguous in source)
        pending = [t for t in tensors if t["name"] not in done_set]
        groups = []
        max_chunk = max_range_mb * 1024 * 1024
        for t in pending:
            if groups:
                prev_list = groups[-1]
                last = prev_list[-1]
                gap = t["abs_offset"] - (last["abs_offset"] + last["nbytes"])
                grp_span = (t["abs_offset"] + t["nbytes"]) - prev_list[0]["abs_offset"]
                # Coalesce if gap <= 4 KB (GGUF 32-byte alignment padding) and total <= max_chunk
                if 0 <= gap <= 4096 and grp_span <= max_chunk:
                    prev_list.append(t)
                    continue
            groups.append([t])

        total_bytes = sum(t["nbytes"] for t in tensors)
        completed_bytes = sum(t["nbytes"] for t in tensors if t["name"] in done_set)
        t0 = time.time()
        session_bytes = 0

        for gi, grp in enumerate(groups):
            r_start = grp[0]["abs_offset"]
            r_end = grp[-1]["abs_offset"] + grp[-1]["nbytes"]
            r_len = r_end - r_start

            if len(grp) == 1 and grp[0]["nbytes"] > max_chunk:
                t = grp[0]
                def prog_cb(n):
                    nonlocal completed_bytes, session_bytes
                    completed_bytes += n
                    session_bytes += n
                stream_write_tensor_v2(src, out_f, t, prog_cb)
            else:
                # Read coalesced range (<= 64 MB) and scatter into v2 layout
                buf = bytearray()
                src.stream_range(r_start, r_len, buf.extend)
                for t in grp:
                    rel = t["abs_offset"] - r_start
                    payload = memoryview(buf)[rel:rel + t["nbytes"]]
                    if t["expert_stride"] > 0:
                        re = t["raw_exp_bytes"]
                        stride = t["expert_stride"]
                        for e in range(t["dims"][2]):
                            out_f.seek(t["dst_offset"] + e * stride)
                            out_f.write(payload[e * re:(e + 1) * re])
                    else:
                        out_f.seek(t["dst_offset"])
                        out_f.write(payload)
                    completed_bytes += t["nbytes"]
                    session_bytes += t["nbytes"]
            progress_milestone(completed_bytes, total_bytes, "Trunk", prog_state)

            for t in grp:
                done_set.add(t["name"])
            out_f.flush()
            state["trunk_done"] = sorted(done_set)
            with open(state_path, "w") as sf:
                json.dump(state, sf)

            dt = max(time.time() - t0, 1e-3)
            mbps = session_bytes / (1024 * 1024) / dt
            pct = 100.0 * completed_bytes / total_bytes
            eta = (total_bytes - completed_bytes) / max(session_bytes / dt, 1.0)
            sys.stdout.write(
                f"\r      Trunk: {pct:5.1f}% ({format_bytes(completed_bytes)} / {format_bytes(total_bytes)}) "
                f"| {mbps:5.1f} MiB/s | ETA {eta/60:4.1f} min  "
            )
            sys.stdout.flush()

        # Ensure exact final file size
        out_f.seek(file_size - 1)
        out_f.write(b"\x00")
        out_f.flush()
        print("\n      Trunk packed successfully!")
    finally:
        out_f.close()


def pack_engram(src, out_path, state_path, dry_run=False, chunk_mb=64):
    print(f"[2/2] Parsing GGUF header for Engram ({format_bytes(src.size)})...")
    _, tensors, _ = parse_gguf_header(src)
    assert len(tensors) == 1 and tensors[0]["name"] == "per_layer_token_embd.weight", \
        f"Unexpected shard2 tensors: {[t['name'] for t in tensors]}"
    t = tensors[0]
    row_dim = t["dims"][0]
    n_rows = t["dims"][1]
    row_bytes = (row_dim // t["blk_elems"]) * t["blk_bytes"]
    total_bytes = n_rows * row_bytes
    assert total_bytes == t["nbytes"]
    file_size = Q4ENG_HEADER_SIZE + total_bytes

    print(f"      Engram: {n_rows:,} rows x {row_dim} ({t['type_name']}, {row_bytes} B/row) = {format_bytes(file_size)}")
    if dry_run:
        return

    state = {}
    if os.path.exists(state_path):
        with open(state_path, "r") as f:
            state = json.load(f)
    done_bytes = int(state.get("engram_done_bytes", 0))

    mode = "r+b" if os.path.exists(out_path) and done_bytes > 0 else "wb"
    if mode == "wb":
        done_bytes = 0
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    out_f = open(out_path, mode)
    try:
        hdr = pack_engram_header(t["q4_type"], row_dim, row_bytes, n_rows, Q4ENG_HEADER_SIZE, file_size)
        out_f.seek(0)
        out_f.write(hdr)
        out_f.flush()

        chunk_size = chunk_mb * 1024 * 1024
        t0 = time.time()
        session_bytes = 0
        prog_state = {"t": 0.0, "b": 0}
        start_done_bytes = done_bytes

        while done_bytes < total_bytes:
            this_len = min(chunk_size, total_bytes - done_bytes)
            out_f.seek(Q4ENG_HEADER_SIZE + done_bytes)
            def write_cb(chunk):
                nonlocal session_bytes
                out_f.write(chunk)
                session_bytes += len(chunk)
                progress_milestone(start_done_bytes + session_bytes, total_bytes, "Engram", prog_state)
            src.stream_range(t["abs_offset"] + done_bytes, this_len, write_cb)
            done_bytes += this_len
            out_f.flush()
            state["engram_done_bytes"] = done_bytes
            with open(state_path, "w") as sf:
                json.dump(state, sf)

            dt = max(time.time() - t0, 1e-3)
            mbps = session_bytes / (1024 * 1024) / dt
            pct = 100.0 * done_bytes / total_bytes
            eta = (total_bytes - done_bytes) / max(session_bytes / dt, 1.0)
            sys.stdout.write(
                f"\r      Engram: {pct:5.1f}% ({format_bytes(done_bytes)} / {format_bytes(total_bytes)}) "
                f"| {mbps:5.1f} MiB/s | ETA {eta/60:4.1f} min  "
            )
            sys.stdout.flush()
        print("\n      Engram packed successfully!")
    finally:
        out_f.close()

# ---------------------------------------------------------------------------
# Synthetic mini-model generator for instant end-to-end C engine testing
# ---------------------------------------------------------------------------

def pack_mtp(src, out_path, state_path, dry_run=False, max_range_mb=64, parsed=None):
    if parsed is None:
        print(f"[MTP] Parsing GGUF header for blk.40 MTP head ({format_bytes(src.size)})...")
        parsed = parse_gguf_header(src)
    meta, all_tensors, data_off = parsed
    hp = extract_hparams(meta)

    mtp_prefix = f"blk.{hp['n_layers']}."
    tensors = [t for t in all_tensors if t["name"].startswith(mtp_prefix)]
    if not tensors:
        raise RuntimeError(f"No MTP tensors found with prefix '{mtp_prefix}'")

    tensors.sort(key=lambda t: t["abs_offset"])
    total_raw = sum(t["nbytes"] for t in tensors)
    print(f"      Found {len(tensors)} MTP tensors ({mtp_prefix}*, {format_bytes(total_raw)})")

    dir_offset = Q4BIN_HEADER_SIZE
    dir_size = len(tensors) * 128
    data_offset = align_up(dir_offset + dir_size)

    dir_bytes, file_size = assign_v2_offsets(tensors, data_offset)
    print(f"      Output {out_path} (q4mtp v2): {format_bytes(file_size)} ({file_size:,} bytes)")
    if dry_run:
        return

    state = {}
    if os.path.exists(state_path):
        with open(state_path, "r") as f:
            state = json.load(f)
    done_set = set(state.get("mtp_done", []))

    mode = "r+b" if os.path.exists(out_path) and done_set else "wb"
    if mode == "wb":
        done_set = set()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    out_f = open(out_path, mode)
    try:
        hdr = pack_q4bin_header(
            len(tensors), 0, 0, dir_offset, dir_size, data_offset, file_size, hp,
            magic=Q4MTP_MAGIC, version=Q4MTP_VERSION,
        )
        out_f.seek(0); out_f.write(hdr)
        out_f.seek(dir_offset); out_f.write(dir_bytes)
        out_f.flush()

        pending = [t for t in tensors if t["name"] not in done_set]
        groups = []
        max_chunk = max_range_mb * 1024 * 1024
        for t in pending:
            if groups:
                prev_list = groups[-1]
                last = prev_list[-1]
                gap = t["abs_offset"] - (last["abs_offset"] + last["nbytes"])
                grp_span = (t["abs_offset"] + t["nbytes"]) - prev_list[0]["abs_offset"]
                if 0 <= gap <= 4096 and grp_span <= max_chunk:
                    prev_list.append(t)
                    continue
            groups.append([t])

        total_bytes = sum(t["nbytes"] for t in tensors)
        completed_bytes = sum(t["nbytes"] for t in tensors if t["name"] in done_set)
        t0 = time.time()
        session_bytes = 0
        prog_state = {"t": 0.0, "b": 0}

        for grp in groups:
            r_start = grp[0]["abs_offset"]
            r_end = grp[-1]["abs_offset"] + grp[-1]["nbytes"]
            r_len = r_end - r_start

            if len(grp) == 1 and grp[0]["nbytes"] > max_chunk:
                t = grp[0]
                def prog_cb(n):
                    nonlocal completed_bytes, session_bytes
                    completed_bytes += n
                    session_bytes += n
                stream_write_tensor_v2(src, out_f, t, prog_cb)
            else:
                buf = bytearray()
                src.stream_range(r_start, r_len, buf.extend)
                for t in grp:
                    rel = t["abs_offset"] - r_start
                    payload = memoryview(buf)[rel:rel + t["nbytes"]]
                    if t["expert_stride"] > 0:
                        re = t["raw_exp_bytes"]
                        stride = t["expert_stride"]
                        for e in range(t["dims"][2]):
                            out_f.seek(t["dst_offset"] + e * stride)
                            out_f.write(payload[e * re:(e + 1) * re])
                    else:
                        out_f.seek(t["dst_offset"])
                        out_f.write(payload)
                    completed_bytes += t["nbytes"]
                    session_bytes += t["nbytes"]
            progress_milestone(completed_bytes, total_bytes, "MTP", prog_state)

            for t in grp:
                done_set.add(t["name"])
            out_f.flush()
            state["mtp_done"] = sorted(done_set)
            with open(state_path, "w") as sf:
                json.dump(state, sf)

            dt = max(time.time() - t0, 1e-3)
            mbps = session_bytes / (1024 * 1024) / dt
            pct = 100.0 * completed_bytes / total_bytes
            sys.stdout.write(
                f"\r      MTP: {pct:5.1f}% ({format_bytes(completed_bytes)} / {format_bytes(total_bytes)}) "
                f"| {mbps:5.1f} MiB/s  "
            )
            sys.stdout.flush()

        out_f.seek(file_size - 1)
        out_f.write(b"\x00")
        out_f.flush()
        print("\n      MTP packed successfully!")
    finally:
        out_f.close()


def generate_synthetic(out_dir):
    """Build a tiny, valid Qwen4-architecture .q4bin + .engram exercising ALL ops & quant types."""
    os.makedirs(out_dir, exist_ok=True)
    q4bin_path = os.path.join(out_dir, "synth.q4bin")
    engram_path = os.path.join(out_dir, "synth.engram")

    # Tiny dimensions (all multiples of 256 so all K/IQ quants work identically!)
    H = 256
    HC = 4
    HC_DIM = H * HC       # 1024
    HC_LR = 64
    L = 4                 # 3 linear (0,1,2) + 1 QSA (3); PLE at layer 1
    V = 512
    N_EXP = 8
    N_USED = 2
    MOE_FF = 256
    SH_FF = 256
    HEAD_DIM = 128
    N_HEADS = 4
    N_KV_HEADS = 2
    ROPE_DIM = 64
    IDX_HEADS = 2
    IDX_DIM = 64
    SSM_K_HEADS = 4
    SSM_V_HEADS = 8
    SSM_STATE = 64        # key_dim=256, val_dim=512, conv_dim=1024
    PLE_HEAD_DIM = 32     # 8 heads * 32 = 256 == H!
    PLE_HEADS_PER = 4     # 2 ngrams * 4 = 8 heads
    PLE_N_HEADS = 8
    PLE_VOCAB_PER = 256

    hp = {
        "vocab_size": V, "hidden_size": H, "n_layers": L, "hc_count": HC, "hc_low_rank": HC_LR,
        "n_heads": N_HEADS, "n_kv_heads": N_KV_HEADS, "head_dim": HEAD_DIM, "rope_dim": ROPE_DIM,
        "full_attn_interval": 4, "indexer_n_heads": IDX_HEADS, "indexer_head_dim": IDX_DIM,
        "indexer_top_k": 16, "indexer_compress": 4,
        "ssm_conv_kernel": 4, "ssm_inner_size": SSM_V_HEADS * SSM_STATE, "ssm_state_size": SSM_STATE,
        "ssm_n_k_heads": SSM_K_HEADS, "ssm_n_v_heads": SSM_V_HEADS,
        "n_experts": N_EXP, "n_experts_used": N_USED, "moe_ff_size": MOE_FF, "shared_ff_size": SH_FF,
        "ple_layer": 1, "ple_ngram_size": 3, "ple_heads_per_ngram": PLE_HEADS_PER,
        "ple_n_heads": PLE_N_HEADS, "ple_head_dim": PLE_HEAD_DIM, "ple_conv_kernel": 4,
        "ple_eos_token_id": 256, "ple_image_token_id": 259,
        "bos_token_id": 256, "eos_token_id": 258, "eot_token_id": 256, "max_context": 4096,
        "rms_norm_eps": 1e-6, "rope_theta": 10000000.0,
        "is_recurrent": [1, 1, 1, 0],
        "ple_multipliers": [23703573157769, 20109073645365, 8052911324071],
        "ple_head_vocab": [PLE_VOCAB_PER] * PLE_N_HEADS,
        "ple_head_offsets": [i * PLE_VOCAB_PER for i in range(PLE_N_HEADS)],
    }

    # Tiny byte-level vocab: 0..255 printable/bytes + special tokens + simple merges
    tokens = [chr(i) if 33 <= i <= 126 else f"<b{i}>" for i in range(256)]
    tokens[32] = "\u0120"  # GPT-2 space glyph Ġ
    tokens[10] = "\u010a"  # GPT-2 newline glyph Ċ
    tokens += ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|image_pad|>"]
    tokens += ["he", "ll", "lo", "hello", "\u0120world"]
    while len(tokens) < V:
        tokens.append(f"<tok{len(tokens)}>")
    types = [1] * V
    for sp in (256, 257, 258, 259):
        types[sp] = 3
    merges = ["h e", "l l", "l o", "he l", "\u0120 w"]
    tok_blob = pack_tokenizer_blob(tokens, types, merges)

    # Deterministic tiny non-zero tensor payloads (F32/Q8_0/IQ4_NL/IQ2_XXS/Q4_K/Q6_K)
    def make_f32(n, val=0.01):
        return struct.pack(f"<{n}f", *([val] * n))

    def make_zeros_dtype(dtype_id, elems):
        q4_meta = {v[0]: (v[2], v[3]) for v in GGML_TO_Q4.values()}
        be, bb = q4_meta[dtype_id]
        nb = elems // be
        # Small non-zero pattern with safe FP16 scale 0x2800 (~0.03125)
        if dtype_id == 0:  # F32
            return make_f32(elems, 0.02)
        if dtype_id == 1:  # F16
            return struct.pack("<H", 0x2800) * elems
        if dtype_id == 2:  # BF16
            return struct.pack("<H", 0x3C80) * elems  # 0.015625
        if dtype_id == 3:  # Q8_0 (2B fp16 + 32B int8)
            blk = struct.pack("<H", 0x2400) + bytes([(i % 5) + 1 for i in range(32)])
            return blk * nb
        if dtype_id == 7:  # IQ4_NL (2B fp16 + 16B nibbles)
            blk = struct.pack("<H", 0x2000) + bytes([0x89] * 16)
            return blk * nb
        if dtype_id == 8:  # IQ2_XXS (2B fp16 + 64B qs)
            blk = struct.pack("<H", 0x2400) + bytes([0x11] * 64)
            return blk * nb
        if dtype_id == 9:  # IQ2_XS
            blk = struct.pack("<H", 0x2400) + bytes([0x05] * 64) + bytes([0x11] * 8)
            return blk * nb
        if dtype_id == 10: # IQ2_S
            blk = struct.pack("<H", 0x2400) + bytes([0x05] * 64) + bytes([0x00] * 8) + bytes([0x11] * 8)
            return blk * nb
        if dtype_id == 11: # IQ3_XXS
            blk = struct.pack("<H", 0x2400) + bytes([0x05] * 96)
            return blk * nb
        if dtype_id == 12: # IQ3_S (2B fp16 d + 64B qs + 8B qh + 32B signs + 4B scales)
            blk = struct.pack("<H", 0x2400) + bytes([0x05] * 64) + bytes([0x00] * 8) + bytes([0x11] * 32) + bytes([0x01] * 4)
            return blk * nb
        # Q4_K / Q5_K / Q6_K
        blk = struct.pack("<H", 0x2400) + bytes([0x01] * (bb - 2))
        return blk * nb

    tensor_defs = [
        ("token_embd.weight", 7, [H, V]),
        ("output_hc_norm.weight", 0, [HC_DIM]),
        ("output_hc_down.weight", 3, [HC_DIM, HC_LR]),
        ("output_hc_up.weight", 3, [HC_LR, HC_DIM]),
        ("output.weight", 5, [H, V]),
    ]
    exp_types = [8, 9, 10, 12]  # One distinct IQ quant per layer (L=4): IQ2_XXS, IQ2_XS, IQ2_S, IQ3_S (new)

    for il in range(L):
        et = exp_types[il]
        tensor_defs += [
            (f"blk.{il}.hc_attn_norm.weight", 0, [HC_DIM]),
            (f"blk.{il}.hc_attn_down_inject.weight", 3, [HC_DIM, HC_LR + HC]),
            (f"blk.{il}.hc_attn_up.weight", 4, [HC_LR, HC_DIM]),
            (f"blk.{il}.hc_ffn_norm.weight", 0, [HC_DIM]),
            (f"blk.{il}.hc_ffn_down_inject.weight", 3, [HC_DIM, HC_LR + HC]),
            (f"blk.{il}.hc_ffn_up.weight", 4, [HC_LR, HC_DIM]),
            (f"blk.{il}.ffn_gate_inp.weight", 0, [H, N_EXP]),
            (f"blk.{il}.ffn_gate_exps.weight", et, [H, MOE_FF, N_EXP]),
            (f"blk.{il}.ffn_up_exps.weight", et, [H, MOE_FF, N_EXP]),
            (f"blk.{il}.ffn_down_exps.weight", et, [MOE_FF, H, N_EXP]),
            (f"blk.{il}.ffn_gate_inp_shexp.weight", 0, [H]),
            (f"blk.{il}.ffn_gate_shexp.weight", 3, [H, SH_FF]),
            (f"blk.{il}.ffn_up_shexp.weight", 3, [H, SH_FF]),
            (f"blk.{il}.ffn_down_shexp.weight", 3, [SH_FF, H]),
        ]
        if hp["is_recurrent"][il]:
            conv_dim = SSM_K_HEADS * SSM_STATE * 2 + SSM_V_HEADS * SSM_STATE
            val_dim = SSM_V_HEADS * SSM_STATE
            tensor_defs += [
                (f"blk.{il}.attn_qkv_gate.weight", 4, [H, conv_dim + val_dim]),
                (f"blk.{il}.ssm_conv1d.weight", 0, [4, conv_dim]),
                (f"blk.{il}.ssm_beta_alpha.weight", 3, [H, SSM_V_HEADS * 2]),
                (f"blk.{il}.ssm_a", 0, [SSM_V_HEADS]),
                (f"blk.{il}.ssm_dt.bias", 0, [SSM_V_HEADS]),
                (f"blk.{il}.ssm_norm.weight", 0, [SSM_STATE]),
                (f"blk.{il}.ssm_out.weight", 6, [val_dim, H]),
            ]
        else:
            tensor_defs += [
                (f"blk.{il}.attn_q.weight", 6, [H, N_HEADS * HEAD_DIM * 2]),
                (f"blk.{il}.attn_k.weight", 6, [H, N_KV_HEADS * HEAD_DIM]),
                (f"blk.{il}.attn_v.weight", 6, [H, N_KV_HEADS * HEAD_DIM]),
                (f"blk.{il}.attn_output.weight", 6, [N_HEADS * HEAD_DIM, H]),
                (f"blk.{il}.attn_q_norm.weight", 0, [HEAD_DIM]),
                (f"blk.{il}.attn_k_norm.weight", 0, [HEAD_DIM]),
                (f"blk.{il}.indexer.q_proj.weight", 2, [H, IDX_HEADS * IDX_DIM]),
                (f"blk.{il}.indexer.k_proj.weight", 2, [H, IDX_DIM]),
                (f"blk.{il}.indexer.q_norm.weight", 0, [IDX_DIM]),
                (f"blk.{il}.indexer.k_norm.weight", 0, [IDX_DIM]),
            ]
        if il == hp["ple_layer"]:
            tensor_defs += [
                (f"blk.{il}.ple_key.weight", 2, [H, HC_DIM]),
                (f"blk.{il}.ple_value.weight", 2, [H, H]),
                (f"blk.{il}.ple_norm_key.weight", 0, [HC_DIM]),
                (f"blk.{il}.ple_norm_query.weight", 0, [HC_DIM]),
                (f"blk.{il}.ple_norm_conv.weight", 0, [HC_DIM]),
                (f"blk.{il}.ple_conv1d.weight", 1, [4, HC_DIM]),
            ]

    tok_offset = Q4BIN_HEADER_SIZE
    dir_offset = align_up(tok_offset + len(tok_blob))
    dir_size = len(tensor_defs) * 128
    data_offset = align_up(dir_offset + dir_size)

    q4_meta = {v[0]: (v[2], v[3]) for v in GGML_TO_Q4.values()}
    synth_tensors = []
    for name, dt, dims in tensor_defs:
        be, bb = q4_meta[dt]
        elems = 1
        for d in dims:
            elems *= d
        nbytes = (elems // be) * bb
        synth_tensors.append({
            "name": name, "q4_type": dt, "dims": dims,
            "blk_elems": be, "blk_bytes": bb, "nbytes": nbytes,
        })
    dir_bytes, file_size = assign_v2_offsets(synth_tensors, data_offset)
    hdr = pack_q4bin_header(len(synth_tensors), tok_offset, len(tok_blob), dir_offset, dir_size, data_offset, file_size, hp)
    with open(q4bin_path, "wb") as f:
        f.write(hdr)
        f.seek(tok_offset); f.write(tok_blob)
        f.seek(dir_offset); f.write(dir_bytes)
        for t in synth_tensors:
            name, dt, dims = t["name"], t["q4_type"], t["dims"]
            if t["expert_stride"] > 0:
                stride = t["expert_stride"]
                for e in range(dims[2]):
                    f.seek(t["dst_offset"] + e * stride)
                    f.write(make_zeros_dtype(dt, dims[0] * dims[1]))
            else:
                elems = 1
                for d in dims:
                    elems *= d
                if name.endswith(".ssm_a"):
                    data = make_f32(elems, -0.5)
                elif "norm" in name:
                    data = make_f32(elems, 1.0)
                else:
                    data = make_zeros_dtype(dt, elems)
                f.seek(t["dst_offset"]); f.write(data)
        f.seek(file_size - 1); f.write(b"\x00")

    # Build synthetic engram
    n_rows = PLE_N_HEADS * PLE_VOCAB_PER
    row_bytes = (PLE_HEAD_DIM // 32) * 18
    eng_data = make_zeros_dtype(7, n_rows * PLE_HEAD_DIM)
    eng_size = Q4ENG_HEADER_SIZE + len(eng_data)
    with open(engram_path, "wb") as f:
        f.write(pack_engram_header(7, PLE_HEAD_DIM, row_bytes, n_rows, Q4ENG_HEADER_SIZE, eng_size))
        f.write(eng_data)

    # Build synthetic MTP head (blk.<L>.* matching real Qwen4-Exp blk.40.*)
    mtp_path = os.path.join(out_dir, "synth.mtp")
    mtp_defs = [
        (f"blk.{L}.nextn.enorm.weight", 0, [H]),
        (f"blk.{L}.nextn.hnorm.weight", 0, [HC_DIM]),
        (f"blk.{L}.nextn.eh_proj.weight", 4, [2 * H, H]),
        (f"blk.{L}.nextn.hc_head_norm.weight", 0, [HC_DIM]),
        (f"blk.{L}.nextn.hc_head_down.weight", 4, [HC_DIM, HC_LR]),
        (f"blk.{L}.nextn.hc_head_up.weight", 4, [HC_LR, HC_DIM]),
        (f"blk.{L}.hc_attn_norm.weight", 0, [HC_DIM]),
        (f"blk.{L}.hc_attn_down_inject.weight", 4, [HC_DIM, HC_LR + HC]),
        (f"blk.{L}.hc_attn_up.weight", 4, [HC_LR, HC_DIM]),
        (f"blk.{L}.hc_ffn_norm.weight", 0, [HC_DIM]),
        (f"blk.{L}.hc_ffn_down_inject.weight", 4, [HC_DIM, HC_LR + HC]),
        (f"blk.{L}.hc_ffn_up.weight", 4, [HC_LR, HC_DIM]),
        (f"blk.{L}.attn_q.weight", 4, [H, N_HEADS * HEAD_DIM * 2]),
        (f"blk.{L}.attn_k.weight", 4, [H, N_KV_HEADS * HEAD_DIM]),
        (f"blk.{L}.attn_v.weight", 4, [H, N_KV_HEADS * HEAD_DIM]),
        (f"blk.{L}.attn_output.weight", 4, [N_HEADS * HEAD_DIM, H]),
        (f"blk.{L}.attn_q_norm.weight", 0, [HEAD_DIM]),
        (f"blk.{L}.attn_k_norm.weight", 0, [HEAD_DIM]),
        (f"blk.{L}.indexer.q_proj.weight", 2, [H, IDX_HEADS * IDX_DIM]),
        (f"blk.{L}.indexer.k_proj.weight", 2, [H, IDX_DIM]),
        (f"blk.{L}.indexer.q_norm.weight", 0, [IDX_DIM]),
        (f"blk.{L}.indexer.k_norm.weight", 0, [IDX_DIM]),
        (f"blk.{L}.ffn_gate_inp.weight", 0, [H, N_EXP]),
        (f"blk.{L}.ffn_gate_exps.weight", 4, [H, MOE_FF, N_EXP]),
        (f"blk.{L}.ffn_up_exps.weight", 4, [H, MOE_FF, N_EXP]),
        (f"blk.{L}.ffn_down_exps.weight", 4, [MOE_FF, H, N_EXP]),
        (f"blk.{L}.ffn_gate_inp_shexp.weight", 0, [H]),
        (f"blk.{L}.ffn_gate_shexp.weight", 4, [H, SH_FF]),
        (f"blk.{L}.ffn_up_shexp.weight", 4, [H, SH_FF]),
        (f"blk.{L}.ffn_down_shexp.weight", 4, [SH_FF, H]),
    ]
    mtp_dir_off = Q4BIN_HEADER_SIZE
    mtp_dir_sz = len(mtp_defs) * 128
    mtp_data_off = align_up(mtp_dir_off + mtp_dir_sz)
    mtp_tensors = []
    for name, dt, dims in mtp_defs:
        be, bb = q4_meta[dt]
        elems = 1
        for d in dims:
            elems *= d
        mtp_tensors.append({
            "name": name, "q4_type": dt, "dims": dims,
            "blk_elems": be, "blk_bytes": bb, "nbytes": (elems // be) * bb,
        })
    m_dir, mtp_size = assign_v2_offsets(mtp_tensors, mtp_data_off)
    m_hdr = pack_q4bin_header(len(mtp_tensors), 0, 0, mtp_dir_off, mtp_dir_sz, mtp_data_off, mtp_size, hp, magic=Q4MTP_MAGIC, version=Q4MTP_VERSION)
    with open(mtp_path, "wb") as f:
        f.write(m_hdr)
        f.seek(mtp_dir_off); f.write(m_dir)
        for t in mtp_tensors:
            name, dt, dims = t["name"], t["q4_type"], t["dims"]
            if t["expert_stride"] > 0:
                stride = t["expert_stride"]
                for e in range(dims[2]):
                    f.seek(t["dst_offset"] + e * stride)
                    f.write(make_zeros_dtype(dt, dims[0] * dims[1]))
            else:
                elems = 1
                for d in dims:
                    elems *= d
                data = make_f32(elems, 1.0) if "norm" in name else make_zeros_dtype(dt, elems)
                f.seek(t["dst_offset"]); f.write(data)
        f.seek(mtp_size - 1); f.write(b"\x00")

    print(f"Generated synthetic v2 model: {q4bin_path} ({format_bytes(file_size)}), {engram_path} ({format_bytes(eng_size)}), {mtp_path} ({format_bytes(mtp_size)})")


def upgrade_v1_to_v2(path):
    """
    Fast local offline upgrader: converts an existing v1 model.q4bin or model.mtp
    to v2 (contiguous hot non-experts + 16KB-page-aligned interleaved [gate|up|down] experts)
    in ~15-20s with ZERO network download! Uses atomic temp file + os.replace().
    """
    if not os.path.exists(path):
        print(f"[upgrade-v2] Skipping missing file: {path}")
        return
    q4_meta = {v[0]: (v[2], v[3]) for v in GGML_TO_Q4.values()}
    t0 = time.time()
    with open(path, "rb") as src_f:
        hdr_raw = bytearray(src_f.read(Q4BIN_HEADER_SIZE))
        magic, ver, nt, res0, tok_off, tok_sz, dir_off, dir_sz, data_off, file_sz = struct.unpack_from("<IIIIQQQQQQ", hdr_raw, 0)
        if magic not in (Q4BIN_MAGIC, Q4MTP_MAGIC):
            raise RuntimeError(f"Unknown magic 0x{magic:08x} in {path}")
        target_ver = Q4BIN_VERSION if magic == Q4BIN_MAGIC else Q4MTP_VERSION
        if ver == target_ver:
            print(f"[upgrade-v2] {path} is already v{ver} — nothing to do.")
            return
        if ver != 1:
            raise RuntimeError(f"Unsupported version v{ver} in {path}")

        print(f"[upgrade-v2] Converting {path} (v1 -> v{target_ver}, {format_bytes(file_sz)})...")
        tok_blob = b""
        if tok_sz > 0:
            src_f.seek(tok_off)
            tok_blob = src_f.read(tok_sz)

        src_f.seek(dir_off)
        tensors = []
        for _ in range(nt):
            raw = src_f.read(128)
            name_b, dt, nd, d0, d1, d2, d3, off, nb, es, _ = struct.unpack("<56sIIQQQQQQQQ", raw)
            name = name_b.split(b"\x00", 1)[0].decode("utf-8")
            dims = [d0, d1, d2, d3][:nd]
            be, bb = q4_meta[dt]
            tensors.append({
                "name": name, "q4_type": dt, "dims": dims,
                "blk_elems": be, "blk_bytes": bb,
                "src_offset": off, "nbytes": nb, "src_expert_stride": es,
            })

        new_dir_bytes, new_file_size = assign_v2_offsets(tensors, data_off)
        struct.pack_into("<IIIQQQQQQ", hdr_raw, 4, target_ver, nt, res0, tok_off, tok_sz, dir_off, dir_sz, data_off, new_file_size)

        tmp_path = path + ".v2.tmp"
        with open(tmp_path, "wb") as out_f:
            out_f.write(hdr_raw)
            if tok_sz > 0:
                out_f.seek(tok_off)
                out_f.write(tok_blob)
            out_f.seek(dir_off)
            out_f.write(new_dir_bytes)

            # 1. Copy all non-expert tensors sequentially
            non_exp = [t for t in tensors if t["expert_stride"] == 0]
            non_exp.sort(key=lambda t: t["dst_offset"])
            written = 0
            total_copy = sum(t["nbytes"] for t in tensors)
            buf_sz = 16 * 1024 * 1024
            for t in non_exp:
                src_f.seek(t["src_offset"])
                out_f.seek(t["dst_offset"])
                rem = t["nbytes"]
                while rem > 0:
                    chunk = src_f.read(min(buf_sz, rem))
                    out_f.write(chunk)
                    rem -= len(chunk)
                    written += len(chunk)

            # 2. Interleave each layer's (gate, up, down) per expert sequentially!
            exp_by_layer = {}
            for t in tensors:
                if t["expert_stride"] > 0:
                    il = int(t["name"].split(".")[1])
                    exp_by_layer.setdefault(il, []).append(t)

            for il in sorted(exp_by_layer.keys()):
                by_role = {}
                for t in exp_by_layer[il]:
                    if t["name"].endswith(".ffn_gate_exps.weight"):
                        by_role["gate"] = t
                    elif t["name"].endswith(".ffn_up_exps.weight"):
                        by_role["up"] = t
                    elif t["name"].endswith(".ffn_down_exps.weight"):
                        by_role["down"] = t
                tg, tu, td = by_role["gate"], by_role["up"], by_role["down"]
                n_exp = tg["dims"][2]

                # Read layer's 3 expert tensors (~210 MiB total) once into RAM, then write strictly sequentially!
                src_f.seek(tg["src_offset"]); g_buf = src_f.read(tg["nbytes"])
                src_f.seek(tu["src_offset"]); u_buf = src_f.read(tu["nbytes"])
                src_f.seek(td["src_offset"]); d_buf = src_f.read(td["nbytes"])

                sg_src, su_src, sd_src = tg["src_expert_stride"], tu["src_expert_stride"], td["src_expert_stride"]
                sg_dst, su_dst, sd_dst = tg["slice_bytes"], tu["slice_bytes"], td["slice_bytes"]
                full_stride = tg["expert_stride"]
                pad_g = b"\x00" * (sg_dst - tg["raw_exp_bytes"])
                pad_u = b"\x00" * (su_dst - tu["raw_exp_bytes"])
                pad_d = b"\x00" * (sd_dst - td["raw_exp_bytes"])
                pad_page = b"\x00" * (full_stride - (sg_dst + su_dst + sd_dst))

                g_mv, u_mv, d_mv = memoryview(g_buf), memoryview(u_buf), memoryview(d_buf)
                out_f.seek(tg["dst_offset"])
                for e in range(n_exp):
                    out_f.write(g_mv[e * sg_src : e * sg_src + tg["raw_exp_bytes"]])
                    if pad_g: out_f.write(pad_g)
                    out_f.write(u_mv[e * su_src : e * su_src + tu["raw_exp_bytes"]])
                    if pad_u: out_f.write(pad_u)
                    out_f.write(d_mv[e * sd_src : e * sd_src + td["raw_exp_bytes"]])
                    if pad_d: out_f.write(pad_d)
                    if pad_page: out_f.write(pad_page)

                written += tg["nbytes"] + tu["nbytes"] + td["nbytes"]
                del g_mv, u_mv, d_mv, g_buf, u_buf, d_buf
                dt_s = max(time.time() - t0, 1e-3)
                pct = 100.0 * written / max(total_copy, 1)
                mbps = written / (1024 * 1024) / dt_s
                sys.stdout.write(f"\r      Layer {il:2d}: {pct:5.1f}% | {mbps:6.1f} MiB/s  ")
                sys.stdout.flush()

            out_f.seek(new_file_size - 1)
            out_f.write(b"\x00")
            out_f.flush()

    os.replace(tmp_path, path)
    dt_s = time.time() - t0
    print(f"\n[upgrade-v2] Upgraded {path} -> v{target_ver} ({format_bytes(new_file_size)}) in {dt_s:.1f}s!")


def main():
    ap = argparse.ArgumentParser(description="HTTP-streaming / local GGUF -> .q4bin + .engram + .mtp packer")
    ap.add_argument("--out-dir", default="weights", help="Output directory for model.q4bin, model.engram & model.mtp")
    ap.add_argument("--repo", default=DEFAULT_REPO, help="Hugging Face repo ID")
    ap.add_argument("--quant", default=DEFAULT_QUANT, help="Quant subdir (default: UD-IQ2_XXS)")
    ap.add_argument("--local-shard1", default=None, help="Optional local path to shard 1 GGUF")
    ap.add_argument("--local-shard2", default=None, help="Optional local path to shard 2 GGUF")
    ap.add_argument("--only-trunk", action="store_true", help="Pack only model.q4bin")
    ap.add_argument("--only-engram", action="store_true", help="Pack only model.engram")
    ap.add_argument("--only-mtp", action="store_true", help="Pack only model.mtp (blk.40 MTP head, ~464 MiB)")
    ap.add_argument("--with-mtp", action="store_true", help="Also pack model.mtp alongside trunk & engram")
    ap.add_argument("--dry-run", action="store_true", help="Inspect headers and print sizes without downloading")
    ap.add_argument("--synthetic", action="store_true", help="Generate tiny synthetic model for testing")
    ap.add_argument("--upgrade-v2", action="store_true", help="Upgrade local v1 model.q4bin & model.mtp to v2 in-place (~20s, no download)")
    args = ap.parse_args()

    if args.synthetic:
        generate_synthetic(args.out_dir)
        return

    os.makedirs(args.out_dir, exist_ok=True)
    state_path = os.path.join(args.out_dir, ".pack_state.json")
    q4bin_path = os.path.join(args.out_dir, "model.q4bin")
    engram_path = os.path.join(args.out_dir, "model.engram")
    mtp_path = os.path.join(args.out_dir, "model.mtp")

    if args.upgrade_v2:
        upgrade_v1_to_v2(q4bin_path)
        upgrade_v1_to_v2(mtp_path)
        return

    base_url = f"https://huggingface.co/{args.repo}/resolve/main/{args.quant}/Qwen4-35B-A3B-{args.quant}"

    if args.only_mtp:
        src1 = LocalByteSource(args.local_shard1) if args.local_shard1 else HTTPByteSource(f"{base_url}-00001-of-00002.gguf")
        pack_mtp(src1, mtp_path, state_path, dry_run=args.dry_run)
        return

    if not args.only_engram:
        src1 = LocalByteSource(args.local_shard1) if args.local_shard1 else HTTPByteSource(f"{base_url}-00001-of-00002.gguf")
        # Parse shard1 header once and reuse for trunk + (optional) MTP
        parsed1 = None
        if args.with_mtp or args.dry_run:
            print(f"[1/2] Parsing GGUF header for trunk ({format_bytes(src1.size)})...")
            parsed1 = parse_gguf_header(src1)
        pack_trunk(src1, q4bin_path, state_path, skip_mtp=True, dry_run=args.dry_run, parsed=parsed1)
        if args.with_mtp:
            pack_mtp(src1, mtp_path, state_path, dry_run=args.dry_run, parsed=parsed1)

    if not args.only_trunk:
        src2 = LocalByteSource(args.local_shard2) if args.local_shard2 else HTTPByteSource(f"{base_url}-00002-of-00002.gguf")
        pack_engram(src2, engram_path, state_path, dry_run=args.dry_run)

if __name__ == "__main__":
    main()
