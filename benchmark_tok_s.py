#!/usr/bin/env python3
import subprocess
import json
import time
import sys
import threading

cmd = [
    "C:/Users/zacha/BigMoeOnEdge/build/cli/bmoe-cli.exe",
    "-m", "D:/repos/Dreamflash/models/DeepSeek-V4-Flash-REAP-IQ2XXS-w2Q2K-AProjQ8-OutQ8-chat-v2.gguf",
    "-c", "512",
    "--moe-stream",
    "--cache-mb", "1500",
    "--dense-weights", "anon",
    "--ngram",
    "--ngram-min-match", "1",
    "--draft", "6",
    "--overlap",
    "--io-threads", "8",
    "-t", "8",
    "--session"
]

proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)

def read_err():
    for line in proc.stderr:
        pass

def read_out():
    for line in proc.stdout:
        print(f"[STDOUT] {line.strip()}", flush=True)

t_e = threading.Thread(target=read_err, daemon=True)
t_o = threading.Thread(target=read_out, daemon=True)
t_e.start()
t_o.start()

time.sleep(25.0)

print("\nSending prompt request...", flush=True)
req = {"prompt": "1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15", "n_predict": 20}
proc.stdin.write(json.dumps(req) + "\n")
proc.stdin.flush()

time.sleep(15.0)
proc.terminate()
