#!/usr/bin/env python3
"""
Zero-dependency HTTP + SSE server for the Qwen4-35B-A3B Bare-Metal Dashboard & Chat UI.
Keeps a single warm ./qwen4 --serve process alive in RAM and streams per-token telemetry.
"""

import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DASH_DIR = os.path.dirname(os.path.abspath(__file__))
BENCH_FILE = os.path.join(DASH_DIR, "benchmarks.json")


def detect_hardware():
    def sysctl_val(key, default=""):
        try:
            out = subprocess.check_output(["sysctl", "-n", key], stderr=subprocess.DEVNULL).decode().strip()
            return out
        except Exception:
            return default

    mem_bytes = int(sysctl_val("hw.memsize", "17179869184") or "17179869184")
    return {
        "chip": sysctl_val("machdep.cpu.brand_string", "Apple Silicon"),
        "p_cores": int(sysctl_val("hw.perflevel0.physicalcpu", "4") or "4"),
        "e_cores": int(sysctl_val("hw.perflevel1.physicalcpu", "4") or "4"),
        "ram_gb": round(mem_bytes / (1024 ** 3), 1),
        "cacheline": int(sysctl_val("hw.cachelinesize", "128") or "128"),
        "dotprod": sysctl_val("hw.optional.arm.FEAT_DotProd", "1") == "1",
        "i8mm": sysctl_val("hw.optional.arm.FEAT_I8MM", "1") == "1",
    }


def normalize_mtp_mode(val):
    s = str(val).strip().lower()
    if s in ("0", "off", "false", "none", ""):
        return "0"
    if s == "auto":
        return "auto"
    try:
        n = max(0, min(3, int(s)))
        return str(n)
    except ValueError:
        return "auto"


class Qwen4Engine:
    def __init__(self, binary, model_path, engram_path, mtp_path=None, mtp_drafts="auto", ctx=8192, threads=4, prefill_threads=0, engine_tag="v1.4.0", pin_non_experts=False, pin_experts_gb=0.0, expert_prefetch=True):
        self.binary = binary
        self.model_path = model_path
        self.engram_path = engram_path
        self.mtp_path = mtp_path
        self.mtp_available = bool(mtp_path and os.path.exists(mtp_path))
        self.mtp_drafts = normalize_mtp_mode(mtp_drafts) if self.mtp_available else "0"
        self.ctx = ctx
        self.threads = threads
        self.prefill_threads = max(threads, int(prefill_threads)) if prefill_threads else threads
        self.engine_tag = engine_tag
        self.pin_non_experts = bool(pin_non_experts)
        self.pin_experts_gb = float(pin_experts_gb)
        self.expert_prefetch = bool(expert_prefetch)
        self.lock = threading.Lock()
        self.proc = None
        self.ready_info = {}
        self.busy = False
        self.ctx_used = 0
        self.last_rss = 0.0
        self.start()

    def start(self):
        cmd = [
            self.binary,
            "--model", self.model_path,
            "--engram", self.engram_path,
            "--ctx", str(self.ctx),
            "-t", str(self.threads),
            "--prefill-threads", str(self.prefill_threads),
            "--serve",
        ]
        if self.pin_non_experts:
            cmd.append("--pin-non-experts")
        if self.pin_experts_gb > 0.0:
            cmd.extend(["--pin-experts-gb", f"{self.pin_experts_gb:.2f}"])
        if not self.expert_prefetch:
            cmd.append("--no-expert-prefetch")
        if self.mtp_available and self.mtp_drafts != "0":
            cmd.extend(["--mtp", self.mtp_path, "--mtp-drafts", self.mtp_drafts])
        print(f"[server] Starting engine: {' '.join(cmd)}", flush=True)
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,
            bufsize=0,
        )
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("qwen4 --serve exited before ready")
        info = json.loads(line.decode("utf-8"))
        if info.get("type") != "ready":
            raise RuntimeError(f"Unexpected startup event: {info}")
        self.ready_info = info
        self.ctx_used = 0
        self.last_rss = float(info.get("rss_gib", 0.0))
        self.prefill_threads = int(info.get("prefill_threads", self.prefill_threads))
        mtp_str = ("AUTO(1D-3D)" if self.mtp_drafts == "auto" else f"{self.mtp_drafts}D") if (self.mtp_available and self.mtp_drafts != "0") else "OFF"
        print(f"[server] Engine ready! load={info['load_ms']:.0f}ms threads={self.threads}d/{self.prefill_threads}p pin={self.pin_non_experts} exp_pin={self.pin_experts_gb:.1f}G mtp={mtp_str} RSS={self.last_rss:.2f} GiB", flush=True)

    def reconfigure(self, pin_non_experts=None, pin_experts_gb=None, threads=None, prefill_threads=None, mtp_drafts=None, ctx=None, engine_tag=None):
        with self.lock:
            if self.busy:
                return False, "Engine is currently generating"
            if pin_non_experts is not None:
                self.pin_non_experts = bool(pin_non_experts)
            if pin_experts_gb is not None:
                self.pin_experts_gb = max(0.0, float(pin_experts_gb))
            if threads is not None:
                self.threads = max(1, min(16, int(threads)))
            if prefill_threads is not None:
                self.prefill_threads = max(self.threads, min(16, int(prefill_threads)))
            elif self.prefill_threads < self.threads:
                self.prefill_threads = self.threads
            if mtp_drafts is not None and self.mtp_available:
                self.mtp_drafts = normalize_mtp_mode(mtp_drafts)
            if ctx is not None:
                self.ctx = max(1024, min(65536, int(ctx)))
            if engine_tag is not None:
                self.engine_tag = str(engine_tag)
            self.close()
            self.start()
            return True, self.ready_info

    def ensure_alive(self):
        if self.proc is None or self.proc.poll() is not None:
            self.start()

    def reset(self):
        with self.lock:
            self.ensure_alive()
            self.proc.stdin.write(b"RESET\n")
            self.proc.stdin.flush()
            line = self.proc.stdout.readline()
            data = json.loads(line.decode("utf-8")) if line else {"type": "reset_ok"}
            self.ctx_used = 0
            self.last_rss = float(data.get("rss_gib", self.last_rss))
            return data

    def stop(self):
        if self.proc and self.proc.poll() is None and self.busy:
            try:
                self.proc.send_signal(signal.SIGUSR1)
                return True
            except Exception:
                return False
        return False

    def _drain_after_abort(self):
        """Consumer stopped before the engine's final event (e.g. browser closed mid-stream).
        Stop the engine and discard its remaining stdout up to done/error so the next
        request's stream starts clean instead of inheriting stale events."""
        if self.proc is None or self.proc.poll() is not None:
            return
        try:
            self.proc.send_signal(signal.SIGUSR1)
        except Exception:
            pass
        while True:
            line = self.proc.stdout.readline()
            if not line:
                break
            try:
                ev = json.loads(line.decode("utf-8"))
            except Exception:
                continue
            if ev.get("type") in ("done", "error"):
                break

    def stream_generate(self, prompt, max_tokens=512, temp=0.6, top_k=20, top_p=0.95, seed=42, no_think=True, raw=False, reset_before=False):
        with self.lock:
            self.ensure_alive()
            self.busy = True
            gen_sent = False
            done_seen = False
            try:
                if reset_before:
                    self.proc.stdin.write(b"RESET\n")
                    self.proc.stdin.flush()
                    rline = self.proc.stdout.readline()
                    if rline:
                        rdata = json.loads(rline.decode("utf-8"))
                        self.ctx_used = 0
                        self.last_rss = float(rdata.get("rss_gib", self.last_rss))

                pb = prompt.encode("utf-8")
                header = f"GEN {int(max_tokens)} {float(temp):.4f} {int(top_k)} {float(top_p):.4f} {int(seed)} {1 if no_think else 0} {1 if raw else 0} {len(pb)}\n".encode("utf-8")
                self.proc.stdin.write(header)
                self.proc.stdin.write(pb)
                self.proc.stdin.flush()
                gen_sent = True

                while True:
                    line = self.proc.stdout.readline()
                    if not line:
                        yield {"type": "error", "message": "Engine process terminated unexpectedly"}
                        break
                    ev = json.loads(line.decode("utf-8"))
                    if "rss_gib" in ev:
                        self.last_rss = float(ev["rss_gib"])
                    if "ctx_used" in ev:
                        self.ctx_used = int(ev["ctx_used"])
                    yield ev
                    if ev.get("type") in ("done", "error"):
                        done_seen = True
                        break
            finally:
                if gen_sent and not done_seen:
                    self._drain_after_abort()
                self.busy = False

    def stream_generate_cached(self, full_chatml, save_prefix_bytes=0, max_tokens=512, temp=0.6, top_k=20, top_p=0.95, seed=42):
        """Prefix-cached generation for OpenAI /v1/chat/completions & multi-turn agents (GENC)."""
        with self.lock:
            self.ensure_alive()
            self.busy = True
            gen_sent = False
            done_seen = False
            try:
                pb = full_chatml.encode("utf-8")
                spb = max(0, min(int(save_prefix_bytes), len(pb)))
                header = f"GENC {int(max_tokens)} {float(temp):.4f} {int(top_k)} {float(top_p):.4f} {int(seed)} {spb} {len(pb)}\n".encode("utf-8")
                self.proc.stdin.write(header)
                self.proc.stdin.write(pb)
                self.proc.stdin.flush()
                gen_sent = True

                while True:
                    line = self.proc.stdout.readline()
                    if not line:
                        yield {"type": "error", "message": "Engine process terminated unexpectedly"}
                        break
                    ev = json.loads(line.decode("utf-8"))
                    if "rss_gib" in ev:
                        self.last_rss = float(ev["rss_gib"])
                    if "ctx_used" in ev:
                        self.ctx_used = int(ev["ctx_used"])
                    yield ev
                    if ev.get("type") in ("done", "error"):
                        done_seen = True
                        break
            finally:
                if gen_sent and not done_seen:
                    self._drain_after_abort()
                self.busy = False

    def stream_compact(self, focus="", max_summary_tokens=480):
        """Summarize active conversation, reset KV/DeltaNet, and re-seed compact summary via SEED."""
        with self.lock:
            self.ensure_alive()
            ctx_before = self.ctx_used
            if ctx_before <= 0:
                yield {"type": "compact_done", "skipped": True, "ctx_before": 0, "ctx_after": 0, "summary": "", "rss_gib": self.last_rss}
                return
            self.busy = True
            t0 = time.time()
            gen_sent = False
            done_seen = False
            try:
                focus_note = f"\nExtra focus requested by user: {focus.strip()}" if focus and focus.strip() else ""
                compact_prompt = (
                    "Summarize our entire conversation so far into a compact, high-density technical handoff note "
                    "(max 300 words). Preserve all concrete facts, file paths, code identifiers, architecture "
                    "decisions, constraints, numbers, and open next steps. Output ONLY the summary with no preamble."
                    + focus_note
                )
                rem_room = max(64, self.ctx - ctx_before - 96)
                gen_budget = min(int(max_summary_tokens), rem_room)

                yield {"type": "compact_start", "ctx_before": ctx_before, "ctx_max": self.ctx}

                pb = compact_prompt.encode("utf-8")
                header = f"GEN {gen_budget} 0.0000 20 0.9500 42 1 0 {len(pb)}\n".encode("utf-8")
                self.proc.stdin.write(header)
                self.proc.stdin.write(pb)
                self.proc.stdin.flush()
                gen_sent = True

                summary_parts = []
                while True:
                    line = self.proc.stdout.readline()
                    if not line:
                        yield {"type": "error", "message": "Engine process terminated during compaction"}
                        return
                    ev = json.loads(line.decode("utf-8"))
                    et = ev.get("type")
                    if et == "token":
                        txt = ev.get("text", "")
                        if txt:
                            summary_parts.append(txt)
                            yield {"type": "compact_token", "text": txt}
                    elif et == "error":
                        done_seen = True
                        yield ev
                        return
                    elif et == "done":
                        done_seen = True
                        break

                summary = "".join(summary_parts).strip()
                if not summary:
                    yield {"type": "error", "message": "Compaction produced an empty summary"}
                    return

                # Reset & re-seed the fresh context cleanly as a cached system summary
                seed_chatml = f"<|im_start|>system\nCompacted conversation summary (continue seamlessly from here):\n{summary}<|im_end|>\n"
                sb = seed_chatml.encode("utf-8")
                self.proc.stdin.write(f"SEED 1 {len(sb)}\n".encode("utf-8"))
                self.proc.stdin.write(sb)
                self.proc.stdin.flush()

                sline = self.proc.stdout.readline()
                if not sline:
                    yield {"type": "error", "message": "Engine terminated during SEED"}
                    return
                sev = json.loads(sline.decode("utf-8"))
                if sev.get("type") != "seed_ok":
                    yield {"type": "error", "message": sev.get("message", "SEED failed")}
                    return

                self.ctx_used = int(sev.get("ctx_used", 0))
                self.last_rss = float(sev.get("rss_gib", self.last_rss))
                yield {
                    "type": "compact_done",
                    "skipped": False,
                    "ctx_before": ctx_before,
                    "ctx_after": self.ctx_used,
                    "ctx_max": self.ctx,
                    "summary": summary,
                    "elapsed_ms": round((time.time() - t0) * 1000.0, 1),
                    "rss_gib": self.last_rss,
                }
            finally:
                if gen_sent and not done_seen:
                    self._drain_after_abort()
                self.busy = False

    def close(self):
        if self.proc and self.proc.poll() is None:
            try:
                self.proc.stdin.write(b"QUIT\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=3)
            except Exception:
                self.proc.kill()


def load_benchmarks():
    if not os.path.exists(BENCH_FILE):
        return []
    try:
        with open(BENCH_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return []


def save_benchmarks(items):
    tmp = BENCH_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(items, f, indent=2, ensure_ascii=False)
    os.replace(tmp, BENCH_FILE)


ENGINE = None
HARDWARE = {}
BENCH_LOCK = threading.Lock()


OPENAI_MODEL_ID = "qwen4-35b-a3b-baremetal"


def extract_message_text(content):
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") in ("text", "input_text"):
                parts.append(str(item.get("text", "")))
        return "".join(parts)
    return str(content)


def format_openai_messages_chatml(messages, no_think=True):
    """Format OpenAI messages[] into exact Qwen4 ChatML and compute leading system-prefix byte boundary."""
    chunks = []
    save_prefix_bytes = 0
    saw_non_system = False
    for msg in messages:
        role = str(msg.get("role", "user")).strip().lower()
        if role == "developer":
            role = "system"
        text = extract_message_text(msg.get("content", ""))
        if role == "assistant" and no_think and not text.startswith("<think>"):
            block = f"<|im_start|>assistant\n<think>\n\n</think>\n\n{text}<|im_end|>\n"
        else:
            block = f"<|im_start|>{role}\n{text}<|im_end|>\n"
        chunks.append(block)
        if role == "system" and not saw_non_system:
            save_prefix_bytes += len(block.encode("utf-8"))
        else:
            saw_non_system = True
    # Assistant generation prompt
    chunks.append("<|im_start|>assistant\n")
    if no_think:
        chunks.append("<think>\n\n</think>\n\n")
    return "".join(chunks), save_prefix_bytes


def map_finish_reason(stop_reason):
    if stop_reason in ("eos", "stop", "stopped"):
        return "stop"
    if stop_reason in ("length", "ctx_limit"):
        return "length"
    return "stop"


class DashboardHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        # Quiet logging except errors
        if args and str(args[1]).startswith(("4", "5")):
            super().log_message(fmt, *args)

    def send_cors_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type, X-Requested-With")

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_cors_headers()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def send_json(self, obj, status=200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_cors_headers()
        self.end_headers()
        self.wfile.write(body)

    def read_json_body(self):
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        return json.loads(raw.decode("utf-8"))

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            index_path = os.path.join(DASH_DIR, "index.html")
            with open(index_path, "rb") as f:
                data = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)
            return

        if parsed.path == "/api/info":
            self.send_json({
                "hardware": HARDWARE,
                "engine": {
                    **ENGINE.ready_info,
                    "tag": ENGINE.engine_tag,
                    "ctx": ENGINE.ctx,
                    "threads": ENGINE.threads,
                    "prefill_threads": ENGINE.prefill_threads,
                    "pin_experts_gb": ENGINE.pin_experts_gb,
                    "mtp_available": ENGINE.mtp_available,
                    "mtp_enabled": bool(ENGINE.mtp_available and ENGINE.mtp_drafts != "0"),
                    "mtp_drafts": ENGINE.mtp_drafts,
                    "busy": ENGINE.busy,
                    "ctx_used": ENGINE.ctx_used,
                    "rss_gib": ENGINE.last_rss,
                    "trunk_gib": round(os.path.getsize(ENGINE.model_path) / (1024 ** 3), 2) if os.path.exists(ENGINE.model_path) else 10.6,
                    "engram_gib": round(os.path.getsize(ENGINE.engram_path) / (1024 ** 3), 2) if os.path.exists(ENGINE.engram_path) else 10.73,
                },
            })
            return

        if parsed.path == "/v1/models":
            now_ts = int(time.time())
            self.send_json({
                "object": "list",
                "data": [{
                    "id": OPENAI_MODEL_ID,
                    "object": "model",
                    "created": now_ts,
                    "owned_by": "qwen4-baremetal",
                    "context_window": ENGINE.ctx,
                }],
            })
            return

        if parsed.path == "/api/benchmarks":
            with BENCH_LOCK:
                self.send_json({"benchmarks": load_benchmarks()})
            return

        self.send_json({"error": "Not found"}, status=404)

    def do_POST(self):
        parsed = urlparse(self.path)
        if parsed.path == "/api/reset":
            res = ENGINE.reset()
            self.send_json(res)
            return

        if parsed.path == "/api/stop":
            stopped = ENGINE.stop()
            self.send_json({"stopped": stopped})
            return

        if parsed.path == "/api/engine/reconfigure":
            req = self.read_json_body()
            pin = req.get("pin_non_experts", ENGINE.pin_non_experts)
            exp_gb = req.get("pin_experts_gb", ENGINE.pin_experts_gb)
            threads = req.get("threads", ENGINE.threads)
            pf_threads = req.get("prefill_threads", ENGINE.prefill_threads)
            mtp_drafts = req.get("mtp_drafts", ENGINE.mtp_drafts)
            ctx = req.get("ctx", ENGINE.ctx)
            tag = req.get("tag")
            ok, res = ENGINE.reconfigure(pin_non_experts=pin, pin_experts_gb=exp_gb, threads=threads, prefill_threads=pf_threads, mtp_drafts=mtp_drafts, ctx=ctx, engine_tag=tag)
            if not ok:
                self.send_json({"error": res}, status=409)
                return
            self.send_json({"ok": True, "engine": {**res, "tag": ENGINE.engine_tag, "ctx": ENGINE.ctx, "threads": ENGINE.threads, "prefill_threads": ENGINE.prefill_threads, "pin_experts_gb": ENGINE.pin_experts_gb, "mtp_available": ENGINE.mtp_available, "mtp_enabled": bool(ENGINE.mtp_available and ENGINE.mtp_drafts != "0"), "mtp_drafts": ENGINE.mtp_drafts}})
            return

        if parsed.path == "/api/compact":
            try:
                req = self.read_json_body()
            except Exception:
                req = {}
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.send_cors_headers()
            self.end_headers()
            try:
                for ev in ENGINE.stream_compact(
                    focus=req.get("focus", ""),
                    max_summary_tokens=int(req.get("max_tokens", 480)),
                ):
                    msg = f"data: {json.dumps(ev, ensure_ascii=False)}\n\n".encode("utf-8")
                    self.wfile.write(msg)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                ENGINE.stop()
            return

        if parsed.path == "/api/benchmarks/save":
            payload = self.read_json_body()
            entry = {
                "id": str(uuid.uuid4())[:8],
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "label": payload.get("label") or ENGINE.engine_tag,
                "engine_tag": ENGINE.engine_tag,
                "preset_id": payload.get("preset_id", "custom"),
                "prompt": payload.get("prompt", ""),
                "output": payload.get("output", ""),
                "params": payload.get("params", {}),
                "stats": payload.get("stats", {}),
                "tps_series": payload.get("tps_series", []),
                "hardware": HARDWARE,
            }
            with BENCH_LOCK:
                items = load_benchmarks()
                items.insert(0, entry)
                save_benchmarks(items)
            self.send_json({"saved": entry})
            return

        if parsed.path == "/v1/chat/completions":
            try:
                req = self.read_json_body()
            except Exception as e:
                self.send_json({"error": {"message": f"Invalid JSON: {e}", "type": "invalid_request_error"}}, status=400)
                return

            messages = req.get("messages")
            if not isinstance(messages, list) or not messages:
                self.send_json({"error": {"message": "'messages' must be a non-empty list", "type": "invalid_request_error"}}, status=400)
                return

            model_name = str(req.get("model") or OPENAI_MODEL_ID)
            max_tokens = int(req.get("max_completion_tokens") or req.get("max_tokens") or 1024)
            temp = float(req.get("temperature", 0.6))
            top_p = float(req.get("top_p", 0.95))
            top_k = int(req.get("top_k", 20))
            seed = int(req.get("seed", 42))
            stream = bool(req.get("stream", False))
            stream_opts = req.get("stream_options") or {}
            include_usage = bool(stream_opts.get("include_usage", False))

            # Optional thinking toggle (default: no_think=True unless enable_thinking=True or no_think=False)
            if "enable_thinking" in req:
                no_think = not bool(req["enable_thinking"])
            elif "no_think" in req:
                no_think = bool(req["no_think"])
            else:
                no_think = True

            raw_stop = req.get("stop")
            if isinstance(raw_stop, str) and raw_stop:
                stop_seqs = [raw_stop]
            elif isinstance(raw_stop, list):
                stop_seqs = [str(s) for s in raw_stop if s]
            else:
                stop_seqs = []

            full_chatml, save_prefix_bytes = format_openai_messages_chatml(messages, no_think=no_think)
            cmpl_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
            created = int(time.time())

            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.send_cors_headers()
                self.end_headers()

                def emit_chunk(delta, finish_reason=None, usage=None):
                    chunk = {
                        "id": cmpl_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_name,
                        "choices": [{
                            "index": 0,
                            "delta": delta,
                            "finish_reason": finish_reason,
                        }],
                    }
                    if usage is not None:
                        chunk["usage"] = usage
                    self.wfile.write(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode("utf-8"))
                    self.wfile.flush()

                try:
                    emit_chunk({"role": "assistant", "content": ""})
                    buf = ""
                    max_stop_len = max((len(s) for s in stop_seqs), default=0)
                    hit_stop = False
                    done_ev = None

                    for ev in ENGINE.stream_generate_cached(
                        full_chatml=full_chatml,
                        save_prefix_bytes=save_prefix_bytes,
                        max_tokens=max_tokens,
                        temp=temp,
                        top_k=top_k,
                        top_p=top_p,
                        seed=seed,
                    ):
                        et = ev.get("type")
                        if et == "token":
                            txt = ev.get("text", "")
                            if not txt or hit_stop:
                                continue
                            if not stop_seqs:
                                emit_chunk({"content": txt})
                            else:
                                buf += txt
                                stop_idx = -1
                                for s in stop_seqs:
                                    idx = buf.find(s)
                                    if idx != -1 and (stop_idx == -1 or idx < stop_idx):
                                        stop_idx = idx
                                if stop_idx != -1:
                                    if stop_idx > 0:
                                        emit_chunk({"content": buf[:stop_idx]})
                                    buf = ""
                                    hit_stop = True
                                    ENGINE.stop()
                                elif len(buf) >= max_stop_len:
                                    flush_n = len(buf) - (max_stop_len - 1)
                                    emit_chunk({"content": buf[:flush_n]})
                                    buf = buf[flush_n:]
                        elif et == "done":
                            done_ev = ev
                        elif et == "error":
                            err_chunk = {"error": {"message": ev.get("message", "Engine error"), "type": "server_error"}}
                            self.wfile.write(f"data: {json.dumps(err_chunk)}\n\n".encode("utf-8"))
                            self.wfile.flush()
                            break

                    if buf and not hit_stop:
                        emit_chunk({"content": buf})

                    fr = "stop" if hit_stop else map_finish_reason((done_ev or {}).get("stop_reason", "stop"))
                    emit_chunk({}, finish_reason=fr)
                    if include_usage and done_ev:
                        pt = int(done_ev.get("prompt_tokens", 0))
                        ct = int(done_ev.get("gen_tokens", 0))
                        cached = int(done_ev.get("cached_tokens", 0))
                        usage_chunk = {
                            "id": cmpl_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_name,
                            "choices": [],
                            "usage": {
                                "prompt_tokens": pt,
                                "completion_tokens": ct,
                                "total_tokens": pt + ct,
                                "prompt_tokens_details": {"cached_tokens": cached},
                            },
                        }
                        self.wfile.write(f"data: {json.dumps(usage_chunk, ensure_ascii=False)}\n\n".encode("utf-8"))
                        self.wfile.flush()
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    ENGINE.stop()
                return

            # Non-streaming JSON response
            parts = []
            done_ev = None
            err_msg = None
            hit_stop = False
            for ev in ENGINE.stream_generate_cached(
                full_chatml=full_chatml,
                save_prefix_bytes=save_prefix_bytes,
                max_tokens=max_tokens,
                temp=temp,
                top_k=top_k,
                top_p=top_p,
                seed=seed,
            ):
                et = ev.get("type")
                if et == "token":
                    txt = ev.get("text", "")
                    if txt and not hit_stop:
                        parts.append(txt)
                        if stop_seqs:
                            joined = "".join(parts)
                            for s in stop_seqs:
                                idx = joined.find(s)
                                if idx != -1:
                                    parts = [joined[:idx]]
                                    hit_stop = True
                                    ENGINE.stop()
                                    break
                elif et == "done":
                    done_ev = ev
                elif et == "error":
                    err_msg = ev.get("message", "Engine error")
                    break

            if err_msg:
                self.send_json({"error": {"message": err_msg, "type": "server_error"}}, status=500)
                return

            content_out = "".join(parts)
            d = done_ev or {}
            pt = int(d.get("prompt_tokens", 0))
            ct = int(d.get("gen_tokens", 0))
            cached = int(d.get("cached_tokens", 0))
            fr = "stop" if hit_stop else map_finish_reason(d.get("stop_reason", "stop"))
            self.send_json({
                "id": cmpl_id,
                "object": "chat.completion",
                "created": created,
                "model": model_name,
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": content_out},
                    "finish_reason": fr,
                }],
                "usage": {
                    "prompt_tokens": pt,
                    "completion_tokens": ct,
                    "total_tokens": pt + ct,
                    "prompt_tokens_details": {"cached_tokens": cached},
                },
                "timings": {
                    "prefill_ms": d.get("prefill_ms", 0.0),
                    "prefill_tps": d.get("prefill_tps", 0.0),
                    "decode_ms": d.get("decode_ms", 0.0),
                    "decode_tps": d.get("decode_tps", 0.0),
                    "ttft_ms": d.get("ttft_ms", 0.0),
                    "cached_tokens": cached,
                },
            })
            return

        if parsed.path == "/api/chat/stream":
            req = self.read_json_body()
            prompt = req.get("prompt", "").strip()
            if not prompt:
                self.send_json({"error": "Empty prompt"}, status=400)
                return

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()

            try:
                for ev in ENGINE.stream_generate(
                    prompt=prompt,
                    max_tokens=req.get("max_tokens", 512),
                    temp=req.get("temp", 0.6),
                    top_k=req.get("top_k", 20),
                    top_p=req.get("top_p", 0.95),
                    seed=req.get("seed", 42),
                    no_think=req.get("no_think", True),
                    raw=req.get("raw", False),
                    reset_before=req.get("reset_before", False),
                ):
                    msg = f"data: {json.dumps(ev, ensure_ascii=False)}\n\n".encode("utf-8")
                    self.wfile.write(msg)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                ENGINE.stop()
            return

        self.send_json({"error": "Not found"}, status=404)

    def do_DELETE(self):
        parsed = urlparse(self.path)
        if parsed.path.startswith("/api/benchmarks/"):
            bid = parsed.path.split("/")[-1]
            with BENCH_LOCK:
                items = [x for x in load_benchmarks() if x.get("id") != bid]
                save_benchmarks(items)
            self.send_json({"deleted": bid})
            return
        self.send_json({"error": "Not found"}, status=404)


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True


def main():
    global ENGINE, HARDWARE
    ap = argparse.ArgumentParser(description="Qwen4 Bare-Metal Dashboard Server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8420)
    ap.add_argument("--model", default=os.path.join(ROOT_DIR, "weights", "model.q4bin"))
    ap.add_argument("--engram", default=os.path.join(ROOT_DIR, "weights", "model.engram"))
    ap.add_argument("--mtp", default=os.path.join(ROOT_DIR, "weights", "model.mtp"), help="Optional blk.40 MTP drafter weights (auto-enabled if present)")
    ap.add_argument("--mtp-drafts", default="auto", help="MTP speculative draft mode (0=OFF, 1..3, or auto=1D<->3D, default=auto)")
    ap.add_argument("--no-mtp", action="store_true", help="Start with MTP speculative decoding disabled")
    ap.add_argument("--binary", default=os.path.join(ROOT_DIR, "qwen4"))
    ap.add_argument("--ctx", type=int, default=8192, help="Max KV cache context length (default: 8192)")
    ap.add_argument("--threads", type=int, default=0, help="Decode worker threads (0 = auto-detect Apple Silicon P-Cores)")
    ap.add_argument("--prefill-threads", type=int, default=0, help="Batched prefill threads (0 = auto hybrid P+E cores)")
    ap.add_argument("--tag", default="v1.4.0", help="Engine version label for benchmark tracking")
    ap.add_argument("--pin-non-experts", action="store_true", help="Pin ~1.66 GiB always-active non-expert weights in anonymous RAM")
    ap.add_argument("--pin-experts-gb", type=float, default=0.0, help="Pin up to N GiB of 3D routed-expert layers (0..K-1) in anonymous RAM")
    ap.add_argument("--no-expert-prefetch", action="store_true", help="Disable post-router MADV_WILLNEED expert prefetching")
    args = ap.parse_args()

    HARDWARE = detect_hardware()
    p_cores = max(1, HARDWARE.get("p_cores", 4))
    e_cores = max(0, HARDWARE.get("e_cores", 0))
    threads = args.threads if args.threads > 0 else p_cores
    if args.prefill_threads > 0:
        prefill_threads = args.prefill_threads
    elif e_cores > 0:
        prefill_threads = max(threads, min(16, p_cores + e_cores))
    else:
        prefill_threads = threads
    mtp_drafts = "0" if args.no_mtp else args.mtp_drafts
    ENGINE = Qwen4Engine(
        args.binary, args.model, args.engram,
        mtp_path=args.mtp, mtp_drafts=mtp_drafts,
        ctx=args.ctx, threads=threads, prefill_threads=prefill_threads, engine_tag=args.tag,
        pin_non_experts=args.pin_non_experts,
        pin_experts_gb=args.pin_experts_gb,
        expert_prefetch=(not args.no_expert_prefetch),
    )

    httpd = ReusableThreadingHTTPServer((args.host, args.port), DashboardHandler)
    print(f"[server] Dashboard live at http://{args.host}:{args.port} (tag={args.tag})", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[server] Shutting down...", flush=True)
    finally:
        ENGINE.close()
        httpd.server_close()


if __name__ == "__main__":
    main()
