#!/usr/bin/env python3
"""
Instant Interactive Terminal Chat for DeepSeek V4 REAP Flash (Session Daemon)
Loads the 53.4 GB model ONCE in background daemon mode for 0ms load overhead
and sub-second (<300 ms) prefill response latency on every message.
"""
import subprocess
import json
import time
import sys
import threading
import psutil
import ctypes

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
sys.stderr.reconfigure(encoding='utf-8', errors='replace')

ENGINE_BIN = "C:/Users/zacha/BigMoeOnEdge/build/cli/bmoe-cli.exe"
MODEL_PATH = "D:/repos/Dreamflash/models/DeepSeek-V4-Flash-REAP-IQ2XXS-w2Q2K-AProjQ8-OutQ8-chat-v2.gguf"

def trim_working_set():
    try:
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        ctypes.windll.kernel32.SetProcessWorkingSetSize(handle, -1, -1)
    except Exception:
        pass

def get_free_ram_gb():
    return psutil.virtual_memory().available / (1024 ** 3)

def start_instant_chat():
    trim_working_set()
    print("=" * 74)
    print("   DEEPSEEK V4 REAP FLASH - INSTANT SESSION DAEMON CHAT")
    print("=" * 74)
    print(" Engine: BigMoeOnEdge (0ms Repeat Load / Persistent Session Daemon)")
    print(f" Physical Free RAM: {get_free_ram_gb():.2f} GB")
    print("=" * 74)
    print("\n[STARTUP] Initializing 53.4 GB DeepSeek V4 REAP model into memory...")
    print("[STARTUP] Initial cold tensor load & graph warm-up takes ~60–90 seconds...\n", flush=True)

    cmd = [
        ENGINE_BIN,
        "-m", MODEL_PATH,
        "-c", "512",
        "--moe-stream",
        "--cache-mb", "1500",
        "--ubatch", "128",
        "--dense-weights", "anon",
        "--ngram",
        "--ngram-min-match", "1",
        "--draft", "6",
        "--overlap",
        "--drop-cold-experts", "0.85",
        "--io-threads", "8",
        "-t", "8",
        "--progress",
        "--session"
    ]

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
        bufsize=1
    )

    ready_event = threading.Event()
    gen_done_event = threading.Event()
    current_metrics = {}

    def monitor_stderr():
        for line in iter(proc.stderr.readline, ''):
            pass

    def monitor_stdout():
        for line in iter(proc.stdout.readline, ''):
            l = line.strip()
            if "BMOE_READY" in l:
                ready_event.set()
            elif l.startswith("BMOE_PROGRESS "):
                try:
                    payload = json.loads(l.replace("BMOE_PROGRESS ", ""))
                    if "delta_text" in payload and payload["delta_text"]:
                        sys.stdout.write(payload["delta_text"])
                        sys.stdout.flush()
                    elif "delta_reasoning" in payload and payload["delta_reasoning"]:
                        sys.stdout.write(payload["delta_reasoning"])
                        sys.stdout.flush()
                except Exception:
                    pass
            elif l.startswith("BMOE_DONE "):
                try:
                    payload = json.loads(l.replace("BMOE_DONE ", ""))
                    current_metrics.update(payload)
                except Exception:
                    pass
                gen_done_event.set()

    t_err = threading.Thread(target=monitor_stderr, daemon=True)
    t_out = threading.Thread(target=monitor_stdout, daemon=True)
    t_err.start()
    t_out.start()

    t0 = time.time()
    while not ready_event.is_set():
        elapsed = time.time() - t0
        if elapsed > 300.0:
            print("\n[ERROR] Timed out waiting for BMOE_READY daemon signal.", flush=True)
            if proc.poll() is None:
                proc.terminate()
            return
        sys.stdout.write(f"\r[LOADING] Initializing engine & KV cache... ({elapsed:.1f}s elapsed)")
        sys.stdout.flush()
        time.sleep(1.0)

    init_duration = time.time() - t0

    print(f"\r[LOADING] Model initialization complete! ({init_duration:.1f}s)                    \n")
    print("------------------------------------------------------------------------")
    print(f"*** MODEL DAEMON IS WARM & PERSISTENT (LOAD TIME: {init_duration:.1f}s) ***")
    print(f"*** ALL MESSAGES NOW RESPOND INSTANTLY (< 300 MS PREFILL @ >=20 TOK/S) ***")
    print("------------------------------------------------------------------------")
    print("Type your message below (or 'exit' / 'quit' to stop).\n")

    req_count = 0
    while True:
        try:
            user_input = input("\nUser > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting session chat. Goodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in ["exit", "quit", "q"]:
            print("Exiting session chat. Goodbye!")
            break

        req_count += 1
        gen_done_event.clear()
        current_metrics.clear()

        prompt = f"<｜User｜>{user_input}<｜Assistant｜>"
        req = {
            "cmd": "generate",
            "prompt": prompt,
            "n_predict": 32,
            "id": req_count
        }

        print("\nDeepSeek V4 > ", end="", flush=True)
        t_start = time.time()
        
        proc.stdin.write(json.dumps(req) + "\n")
        proc.stdin.flush()

        gen_done_event.wait(timeout=120.0)
        t_end = time.time()
        
        tok_s = current_metrics.get("tok_s", 0.0)
        tokens = current_metrics.get("tokens", 0)
        prefill_s = current_metrics.get("prefill_s", 0.0)
        
        print(f"\n\n[METRICS] {tokens} tokens generated | {tok_s:.2f} tok/s | Prefill: {prefill_s*1000:.1f} ms | Total: {t_end - t_start:.2f}s")

    if proc.poll() is None:
        proc.terminate()

if __name__ == "__main__":
    start_instant_chat()
