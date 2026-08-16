#!/usr/bin/env python3
"""
DeepSeek V4 REAP Flash - Instant Persistent Session Chat Terminal
Engine: BigMoeOnEdge (bmoe-cli.exe) with Custom GPU DFlash Neural Speculation

Features & Speed Fixes:
1. Safe Startup: Memory trimmer thread starts ONLY after engine is warm to prevent load allocation crashes.
2. Crash Detection: Launcher immediately catches engine exit codes instead of hanging on a counter.
3. Custom DFlash GPU Model: Loads DSV4-Flash-DSpark-draft-bf16.gguf onto GPU VRAM (--draft 4).
4. Sub-200ms Prefill Latency: Reuses KV cache across turns (clear_kv: False).
5. Live Reasoning Stream: Displays [Thinking...] tokens live in gray ANSI color.
6. Synchronized UI: Prevents prompt text interleaving with input prompt line.
"""
import subprocess
import json
import time
import sys
import threading
import psutil
import ctypes
import os

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
sys.stderr.reconfigure(encoding='utf-8', errors='replace')

# build-hip is the only build with a GPU backend; the sibling build/ is CPU-only and
# silently ignores --dflash-gpu-layers. The exe must run from bin/ next to ggml-hip.dll.
ENGINE_BIN = "C:/Users/zacha/BigMoeOnEdge/build-hip/bin/bmoe-cli.exe"
MODEL_PATH = "D:/repos/Dreamflash/models/DeepSeek-V4-Flash-REAP-IQ2XXS-w2Q2K-AProjQ8-OutQ8-chat-v2.gguf"
# -tl40 copy: the shipped drafters declare target_layers [41,42,43] but the target model has
# 43 layers (0..42), so layer 43 asserts in set_embeddings_layer_inp. This copy uses [40,41,42].
DFLASH_MODEL_PATH = "C:/Users/zacha/dreamflash/models/DSV4-Flash-DSpark-draft-bf16-tl40.gguf"

PROCESS_ALL_ACCESS = 0x1F0FFF

COLOR_GRAY = "\033[90m"
COLOR_RESET = "\033[0m"
COLOR_GREEN = "\033[92m"
COLOR_CYAN = "\033[96m"
COLOR_BOLD = "\033[1m"

def trim_proc_memory(pid):
    try:
        hProcess = ctypes.windll.kernel32.OpenProcess(PROCESS_ALL_ACCESS, False, pid)
        if hProcess:
            ctypes.windll.kernel32.SetProcessWorkingSetSize(hProcess, -1, -1)
            ctypes.windll.kernel32.CloseHandle(hProcess)
    except Exception:
        pass

def cleanup_orphans():
    try:
        subprocess.run(
            ["powershell", "-Command", "Stop-Process -Name bmoe-cli -Force -ErrorAction SilentlyContinue; [System.GC]::Collect()"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )
    except Exception:
        pass

def get_free_ram_gb():
    return psutil.virtual_memory().available / (1024 ** 3)

def start_clean_chat():
    print("[CLEANUP] Flushing orphan processes...", flush=True)
    cleanup_orphans()
    time.sleep(1.0)

    free_ram = get_free_ram_gb()
    print("=" * 76)
    print("   DEEPSEEK V4 REAP FLASH - GPU DFLASH PERSISTENT DAEMON CHAT")
    print("=" * 76)
    print(" Engine: BigMoeOnEdge (Zero-Reload Session Daemon)")
    print(f" Neural Drafter: Custom DFlash GPU Model ({os.path.basename(DFLASH_MODEL_PATH)})")
    print(f" Initial Free Physical RAM: {free_ram:.2f} GB")
    print(" Commands: '/think off' (direct fast mode), '/think on' (show reasoning stream)")
    print("=" * 76)
    print("\n[STARTUP] Initializing 53.4 GB DeepSeek V4 REAP + DFlash GPU Drafter into memory...")
    print("[STARTUP] Cold tensor load & graph warm-up taking place...\n", flush=True)

    cmd = [
        ENGINE_BIN,
        "-m", MODEL_PATH,
        "-c", "512",
        "--moe-stream",
        "--cache-mb", "800",
        "--force-cache",
        "--ubatch", "128",
        "--dense-weights", "mmap",
        "--dflash",
        "--dflash-model", DFLASH_MODEL_PATH,
        "--dflash-gpu-layers", "99",
        "--draft", "4",
        "--overlap",
        "--drop-cold-experts", "0.95",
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
    is_thinking = [False]
    stderr_logs = []

    def monitor_stderr():
        for line in iter(proc.stderr.readline, ''):
            l = line.strip()
            if l:
                stderr_logs.append(l)
                if len(stderr_logs) > 30:
                    stderr_logs.pop(0)

    def monitor_stdout():
        for line in iter(proc.stdout.readline, ''):
            l = line.strip()
            if "BMOE_READY" in l:
                ready_event.set()
            elif l.startswith("BMOE_PROGRESS "):
                try:
                    payload = json.loads(l.replace("BMOE_PROGRESS ", ""))
                    reasoning_piece = payload.get("delta_reasoning")
                    text_piece = payload.get("delta_text")

                    if reasoning_piece:
                        if not is_thinking[0]:
                            sys.stdout.write(f"\n{COLOR_GRAY}[Thinking: ")
                            is_thinking[0] = True
                        sys.stdout.write(reasoning_piece)
                        sys.stdout.flush()

                    if text_piece:
                        if is_thinking[0]:
                            sys.stdout.write(f"]{COLOR_RESET}\n\n{COLOR_BOLD}DeepSeek V4 >{COLOR_RESET} ")
                            is_thinking[0] = False
                        sys.stdout.write(text_piece)
                        sys.stdout.flush()
                except Exception:
                    pass
            elif l.startswith("BMOE_DONE "):
                try:
                    payload = json.loads(l.replace("BMOE_DONE ", ""))
                    current_metrics.update(payload)
                except Exception:
                    pass
                if is_thinking[0]:
                    sys.stdout.write(f"]{COLOR_RESET}\n")
                    is_thinking[0] = False
                gen_done_event.set()

    t_err = threading.Thread(target=monitor_stderr, daemon=True)
    t_out = threading.Thread(target=monitor_stdout, daemon=True)
    t_err.start()
    t_out.start()

    t0 = time.time()
    while not ready_event.is_set():
        if proc.poll() is not None:
            print(f"\n\n[ERROR] Engine process terminated during startup with exit code {proc.returncode}!", flush=True)
            if stderr_logs:
                print("\nLast engine logs:")
                print("\n".join(stderr_logs[-10:]))
            return
        elapsed = time.time() - t0
        sys.stdout.write(f"\r[LOADING] Initializing engine, DFlash GPU model & KV cache... ({elapsed:.1f}s elapsed | Free RAM: {get_free_ram_gb():.2f} GB)")
        sys.stdout.flush()
        time.sleep(1.0)

    init_duration = time.time() - t0

    # Start active RAM trimmer ONLY AFTER engine warm-up completes.
    # SetProcessWorkingSetSize(-1, -1) empties the working set, which evicts the LRU expert
    # cache (--cache-mb) along with everything else. Trimming during generation therefore
    # forces every routed expert back off the SSD and destroys throughput: the cache hit rate
    # is what streamed decode depends on. Trim only while idle at the prompt, never mid-turn.
    stop_trimmer = threading.Event()
    is_generating = threading.Event()

    def background_trimmer():
        while not stop_trimmer.is_set():
            if proc.poll() is not None:
                break
            if not is_generating.is_set():
                trim_proc_memory(proc.pid)
            time.sleep(2.0)

    t_trim = threading.Thread(target=background_trimmer, daemon=True)
    t_trim.start()

    print(f"\r[LOADING] Engine & Custom GPU DFlash Drafter initialized! ({init_duration:.1f}s | Free RAM: {get_free_ram_gb():.2f} GB)          \n")
    print("------------------------------------------------------------------------")
    print(f"*** DFLASH GPU DRAFT DAEMON IS WARM & READY (LOAD TIME: {init_duration:.1f}s) ***")
    print(f"*** MULTI-TURN PROMPTS RESPOND WITH SUB-200MS PREFILL LATENCY ***")
    print("------------------------------------------------------------------------")
    print("Commands: '/think off' (instant direct answers), '/think on' (show reasoning stream)")
    print("Type your message below (or 'exit' / 'quit' to stop).\n")

    req_count = 0
    full_chat_history = ""
    think_mode = False

    while True:
        try:
            user_input = input(f"\n{COLOR_CYAN}User >{COLOR_RESET} ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting session chat. Goodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in ["exit", "quit", "q"]:
            print("Exiting session chat. Goodbye!")
            break
        if user_input.lower() == "/think off":
            think_mode = False
            print(f"{COLOR_GREEN}[SETTINGS] Reasoning disabled. Direct response mode active.{COLOR_RESET}")
            continue
        if user_input.lower() == "/think on":
            think_mode = True
            print(f"{COLOR_GREEN}[SETTINGS] Reasoning enabled. Thinking stream active.{COLOR_RESET}")
            continue

        req_count += 1
        gen_done_event.clear()
        current_metrics.clear()
        is_thinking[0] = False

        turn_prompt = f"<｜User｜>{user_input}<｜Assistant｜>"
        if req_count == 1:
            full_chat_history = turn_prompt
            clear_kv = True
        else:
            full_chat_history += turn_prompt
            clear_kv = False

        req = {
            "cmd": "generate",
            "prompt": full_chat_history,
            "n_predict": 128,
            "id": req_count,
            "think": think_mode,
            "clear_kv": clear_kv
        }

        print(f"\n{COLOR_BOLD}DeepSeek V4 >{COLOR_RESET} ", end="", flush=True)
        t_start = time.time()

        is_generating.set()
        try:
            proc.stdin.write(json.dumps(req) + "\n")
            proc.stdin.flush()

            # Bounded wait: if the engine aborts mid-generation it never emits BMOE_DONE, and
            # an unbounded wait() would hang the launcher forever instead of reporting the crash.
            while not gen_done_event.wait(timeout=1.0):
                if proc.poll() is not None:
                    print(f"\n\n[ERROR] Engine exited with code {proc.returncode} during generation!", flush=True)
                    if stderr_logs:
                        print("\nLast engine logs:")
                        print("\n".join(stderr_logs[-10:]))
                    return
        finally:
            is_generating.clear()
        t_end = time.time()

        tok_s = current_metrics.get("tok_s", 0.0)
        tokens = current_metrics.get("tokens", 0)
        prefill_s = current_metrics.get("prefill_s", 0.0)
        prefill_ms = prefill_s * 1000.0
        generated_text = current_metrics.get("text", "")
        reasoning_text = current_metrics.get("reasoning", "")

        if reasoning_text and think_mode:
            full_chat_history += f"<think>{reasoning_text}</think>{generated_text}"
        else:
            full_chat_history += generated_text

        print(f"\n{COLOR_GRAY}[METRICS] {tokens} tokens generated | {tok_s:.2f} tok/s | Prefill: {prefill_ms:.1f} ms | Total: {t_end - t_start:.2f}s{COLOR_RESET}")

    stop_trimmer.set()
    if proc.poll() is None:
        proc.terminate()

if __name__ == "__main__":
    start_clean_chat()
