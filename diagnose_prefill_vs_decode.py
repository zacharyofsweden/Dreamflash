#!/usr/bin/env python3
"""
Diagnose Prefill Latency vs Decode Latency on DeepSeek V4
"""
import subprocess
import time
import re
import sys

def diagnose():
    engine = "C:/Users/zacha/BigMoeOnEdge/build/cli/bmoe-cli.exe"
    model = "D:/repos/Dreamflash/models/DeepSeek-V4-Flash-REAP-IQ2XXS-w2Q2K-AProjQ8-OutQ8-chat-v2.gguf"
    
    short_prompt = "Explain DeepSeek V4 MoE architecture in one sentence."
    long_prompt = """System Architecture & Infrastructure Overview:
The DeepSeek V4 Mixture of Experts (MoE) architecture implements sparse expert streaming from high-speed NVMe solid-state storage.
Key components include dense attention prefill layers, active working set RAM purger, speculative draft decoding using n-gram pattern matching, and expert LRU cache.

Based on the architectural overview above, provide a comprehensive breakdown of:
- How MoE expert streaming minimizes physical system RAM footprint.
- The interaction between speculative draft verification and NVMe I/O prefetching.
- Recommended configuration parameters for maximum generation throughput.
"""
    
    print("=== PREFILL VS DECODE LATENCY DIAGNOSTIC ===")
    print("Testing Short Prompt (10 words) vs Long Prompt (111 words)...")
    
    for label, prompt in [("SHORT PROMPT", short_prompt), ("LONG PROMPT", long_prompt)]:
        cmd = [
            engine,
            "-m", model,
            "-p", prompt,
            "-n", "16",
            "-c", "512",
            "--moe-stream",
            "--cache-mb", "1500",
            "--ubatch", "128",
            "--dense-weights", "anon",
            "--ngram",
            "--draft", "4",
            "--overlap",
            "--io-threads", "8",
            "-t", "8"
        ]
        
        start = time.time()
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace")
        elapsed = time.time() - start
        out = res.stdout + "\n" + res.stderr
        
        prefill_match = re.search(r"prefill:.*?\(([\d\.]+)\s*tok/s\)|prefill:\s*\d+\s*tokens,\s*([\d\.]+)\s*s", out)
        decode_match = re.search(r"decode\s*([\d\.]+)\s*s/token|generation:.*?\(([\d\.]+)\s*tok/s\)", out)
        
        print(f"\n--- {label} ---")
        print(f"Total Elapsed Time: {elapsed:.2f} seconds")
        if prefill_match:
            print(f"Prefill Timing Info: {prefill_match.group(0)}")
        if decode_match:
            print(f"Decode Timing Info: {decode_match.group(0)}")
        
        # Print perf section if present
        perf_idx = out.find("=== perf ===")
        if perf_idx != -1:
            print(out[perf_idx:perf_idx+600])

if __name__ == "__main__":
    diagnose()
