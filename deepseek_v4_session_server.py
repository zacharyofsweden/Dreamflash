#!/usr/bin/env python3
"""
DeepSeek-V4 Persistent Session Client & Long-Context Benchmark
Tests sub-second prefill and generation tok/s across persistent session queries.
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

class SessionServerRunner:
    def __init__(self, cache_mb=1500, ctx_size=2048, threads=8):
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

    def start(self):
        print("=== LAUNCHING DEEPSEEK-V4 PERSISTENT SESSION DAEMON ===")
        print(f"Initial Free System RAM: {get_free_ram_gb():.2f} GB")
        self.proc = subprocess.Popen(
            self.cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
            bufsize=1
        )
        
        def log_err():
            for line in self.proc.stderr:
                l = line.strip()
                if "loaded meta data" in l or "bmoe:" in l or "set_n_threads" in l:
                    print(f"[DAEMON INIT] {l}", flush=True)

        t = threading.Thread(target=log_err, daemon=True)
        t.start()
        
        print("Waiting 26s for GGUF model tensor allocation...", flush=True)
        time.sleep(26.0)
        print(f"*** DAEMON READY — PERSISTENT MODEL IN MEMORY (Free RAM: {get_free_ram_gb():.2f} GB) ***\n", flush=True)

    def query(self, prompt, n_predict=16):
        req = {"cmd": "generate", "prompt": prompt, "n_predict": n_predict, "id": 1}
        print(f"[REQUEST] Sending prompt length: {len(prompt)} chars | n_predict: {n_predict}")
        
        t0 = time.time()
        self.proc.stdin.write(json.dumps(req) + "\n")
        self.proc.stdin.flush()
        
        ttft = None
        lines = []
        
        while True:
            line = self.proc.stdout.readline()
            if not line:
                break
            t_now = time.time()
            if ttft is None:
                ttft = (t_now - t0) * 1000.0
            
            clean = line.strip()
            if clean:
                lines.append(clean)
                print(f"[OUTPUT] {clean[:120]}")
            if "done" in clean or "}" in clean:
                break
                
        elapsed = time.time() - t0
        print(f"[METRIC] Time To First Token (TTFT): {ttft:.1f} ms" if ttft else "[METRIC] TTFT: N/A")
        print(f"[METRIC] Total Prompt Execution Duration: {elapsed:.2f} s")
        print(f"[SYSTEM METRIC] Remaining Free RAM: {get_free_ram_gb():.2f} GB\n")

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            self.proc.wait(timeout=5)
            print("Daemon stopped cleanly.")

if __name__ == "__main__":
    runner = SessionServerRunner(cache_mb=1500, ctx_size=2048, threads=8)
    try:
        runner.start()
        
        # Test Query 1: Short Prompt
        runner.query("DeepSeek V4 MoE architecture features expert streaming and", n_predict=12)
        
        # Test Query 2: Medium Prompt
        long_prompt = "DeepSeek V4 architecture uses sparse expert streaming directly from NVMe SSD storage to enable large language model inference on memory-constrained hardware systems. " * 10
        runner.query(long_prompt, n_predict=16)
        
    finally:
        runner.stop()
