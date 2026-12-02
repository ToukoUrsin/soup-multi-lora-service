#!/usr/bin/env python3
"""Builds the Kaggle test/run script with the solution files embedded."""
import base64, json, os, sys
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
mode = sys.argv[1]
out = sys.argv[2]
files = {}
for n in ("run.sh", "server.py", "worker.py"):
    files[n] = base64.b64encode(open(os.path.join(R, n), "rb").read()).decode()
env = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
src = open(os.path.join(R, "tools", "kaggle_main.py")).read()
src = src.replace("__FILES__", json.dumps(files)).replace("__MODE__", mode).replace("__ENV__", json.dumps(env))
os.makedirs(out, exist_ok=True)
open(os.path.join(out, "main.py"), "w").write(src)
