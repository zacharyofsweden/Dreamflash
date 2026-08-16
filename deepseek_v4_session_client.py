#!/usr/bin/env python3
"""
DeepSeek V4 High-Performance Session Daemon Client
Connects to bmoe-cli.exe --session for 0ms load time & fast prefill.
"""
import subprocess
import json
import time
import sys
import threading
import psutil

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
sys.stderr.reconfigure(encoding='utf-8', errors='replace')

ENGINE_BIN = "C:/Users/zacha/BigMoeOnEdge/build/cli/bmoe-cli.exe"
MODEL_PATH = "D:/repos/Dreamflash/models/DeepSeek-V4-Flash-REAP-IQ2XXS-w2Q2K-AProjQ8-OutQ8-chat-v2.gguf"

def get_free_ram_gb():
    return psutil.virtual_memory().available / (1024 ** 3)

class DeepSeekSessionClient:
    def __init__(self, cache_mb=1500, ctx_size=512, threads=8):
        self.cmd = [
            ENGINE_BIN,
            "-m", MODEL_PATH,
            "-c", str(ctx_size),
            "--moe-stream",
            "--cache-mb", str(cache_mb),
            "--ubatch", "128",
            "--dense-weights", "anon",
            "--ngram",
            "--ngram-min-match", "1",
            "--draft", "6",
            "--overlap",
            "--io-threads", str(threads),
            "-t", str(threads),
            "--progress",
            "--session"
        ]
        self.proc = None
        self.ready_event = threading.Event()
        self.load_info = None

    def start(self):
        print("=== STARTING DEEPSEEK-V4 SESSION DAEMON ===")
        print(f"[SYSTEM METRIC] Initial Free RAM: {get_free_ram_gb():.2f} GB")
        
        self.proc = subprocess.Popen(
            self.cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
            bufsize=1
        )
        
        def monitor_stderr():
            for line in iter(self.proc.stderr.readline, ''):
                l_str = line.strip()
                if any(k in l_str for k in ["bmoe:", "llama_", "set_n_threads", "BMOE_"]):
                    print(f"  [DAEMON STDERR] {l_str}", flush=True)

        t_err = threading.Thread(target=monitor_stderr, daemon=True)
        t_err.start()

        def monitor_stdout():
            for line in iter(self.proc.stdout.readline, ''):
                l_str = line.strip()
                if not l_str:
                    continue
                print(f"  [DAEMON STDOUT] {l_str}", flush=True)
                if "BMOE_READY" in l_str or "BMOE_LOAD" in l_str:
                    try:
                        self.load_info = json.loads(l_str.replace("BMOE_READY ", "").replace("BMOE_LOAD ", ""))
                    except Exception:
                        pass
                    self.ready_event.set()

        t_out = threading.Thread(target=monitor_stdout, daemon=True)
        t_out.start()
        
        print("Waiting for daemon BMOE_READY signal (~24s)...", flush=True)
        t0 = time.time()
        if self.ready_event.wait(timeout=45.0):
            print(f"*** DAEMON READY IN {time.time() - t0:.2f}s ***")
            if self.load_info:
                print(f"[DAEMON METRIC] Model Load Time: {self.load_info.get('load_s', 0):.2f}s | Architecture: {self.load_info.get('arch')}")
            print(f"[SYSTEM METRIC] Free System RAM: {get_free_ram_gb():.2f} GB\n", flush=True)
        else:
            print("[WARNING] Timed out waiting for BMOE_READY, proceeding...", flush=True)

    def generate(self, prompt, n_predict=16, req_id=1):
        if not self.proc or self.proc.poll() is not None:
            raise RuntimeError("Daemon process is not running!")
            
        req = {
            "cmd": "generate",
            "prompt": prompt,
            "n_predict": n_predict,
            "id": req_id
        }
        
        print(f"\n[REQUEST #{req_id}] Prompt: '{prompt[:60]}...' | n_predict: {n_predict}")
        t0 = time.time()
        self.proc.stdin.write(json.dumps(req) + "\n")
        self.proc.stdin.flush()
        
        # Give process time to execute request and emit progress/done lines
        time.sleep(15.0)
        t_total = time.time() - t0
        print(f"[REQUEST #{req_id}] Total request window: {t_total:.2f}s | Free RAM: {get_free_ram_gb():.2f} GB")

    def stop(self):
        if self.proc and self.proc.poll() is None:
            print("Stopping session daemon...")
            self.proc.terminate()
            self.proc.wait(timeout=5)
            print("Daemon stopped cleanly.")

if __name__ == "__main__":
    client = DeepSeekSessionClient(cache_mb=1500, ctx_size=512, threads=8)
    try:
        client.start()
        
        # Query 1
        client.generate("DeepSeek V4 MoE architecture features expert streaming and", n_predict=12, req_id=1)
        
        # Query 2 (0ms model load time!)
        client.generate("Key advantages of Mixture of Experts expert streaming on NVMe SSD:", n_predict=12, req_id=2)
        
    finally:
        client.stop()
