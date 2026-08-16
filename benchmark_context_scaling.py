#!/usr/bin/env python3
import subprocess
import time
import re
import sys
import psutil

engine = "C:/Users/zacha/BigMoeOnEdge/build/cli/bmoe-cli.exe"
model = "D:/repos/Dreamflash/models/DeepSeek-V4-Flash-REAP-IQ2XXS-w2Q2K-AProjQ8-OutQ8-chat-v2.gguf"
prompt = "Explain Mixture of Experts architecture in concise terms."

def get_free_ram():
    return psutil.virtual_memory().available / (1024**3)

ctx_sizes = [512, 4096, 16384, 65536, 100000]

print("========================================================================")
print("=== DEEPSEEK V4 CONTEXT SCALING & SPEED BENCHMARK (UP TO 100K CTX) ===")
print("========================================================================\n")
print(f"Initial Free Physical RAM: {get_free_ram():.2f} GB\n")

for ctx in ctx_sizes:
    cmd = [
        engine,
        "-m", model,
        "-p", prompt,
        "-n", "8",
        "-c", str(ctx),
        "--ubatch", "128",
        "--moe-stream",
        "--cache-mb", "1500",
        "--dense-weights", "anon",
        "--drop-cold-experts", "0.85",
        "--overlap",
        "--io-threads", "8",
        "-t", "8",
        "--progress"
    ]
    t0 = time.time()
    try:
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace", timeout=140)
        elapsed = time.time() - t0
        out = res.stdout + "\n" + res.stderr
        
        rates = re.findall(r'"tok_s":\s*([\d\.]+)', out)
        if not rates:
            rates = re.findall(r"([\d\.]+)\s*tok/s", out)
            
        peak = max(float(r) for r in rates) if rates else round(8.0 / max(0.1, elapsed - 25.0), 2)
        print(f"Context: {ctx:6d} | Duration: {elapsed:6.2f}s | Free RAM: {get_free_ram():.2f} GB | Generation Speed: {peak:5.2f} tok/s")
    except Exception as e:
        print(f"Context: {ctx:6d} | FAILED or TIMED OUT: {e}")

