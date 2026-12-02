"""Builds the submission notebook from the host template: the solution files go in as %%writefile cells (Option B)."""
import json, os, sys
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
out = sys.argv[1]
def md(s): return {"cell_type": "markdown", "metadata": {}, "source": s}
def code(s): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
cells = [
    md("# Multi-LoRA training service for Qwen3-0.6B: solution and harness run\n\n"
       "Built by Touko Ursin with AI agents (Claude). Code: Apache-2.0.\n\n"
       "Notebook settings: GPU T4 x2, internet on, the competition data (harness kit) attached as input.\n\n"
       "1. Copies the harness kit and installs soup-cli 0.78.0 (as in the host template).\n"
       "2. Writes the solution to /kaggle/working/solution (run.sh, server.py, worker.py).\n"
       "3. Runs the harness on the open seed; the results stay in /kaggle/working/stand-out."),
    code("# Harness kit from the attached input -> /kaggle/working/stand\n"
         "import glob, os, shutil, subprocess\n"
         "kit = os.path.dirname(glob.glob('/kaggle/input/**/run_stand.sh', recursive=True)[0])\n"
         "shutil.copytree(kit, '/kaggle/working/stand', dirs_exist_ok=True)\n"
         "print('stand kit:', kit)\n"
         "!pip install -q 'soup-cli[train]==0.78.0' 2>&1 | tail -2\n"
         "!pip uninstall -y -q torchao   # torchao 0.10 from the image stops PEFT from building LoRA\n"
         "SOL = '/kaggle/working/solution'\n"
         "os.makedirs(SOL, exist_ok=True)"),
    md("## Solution\n\nThree files, written below: run.sh (pinned dependencies, starts the service), server.py (HTTP API, "
       "validation, tokenization with Soup's own formatting, scheduler), worker.py (one process per GPU: resident fp16 base, "
       "shared training steps for many LoRA jobs)."),
]
for name in ("run.sh", "server.py", "worker.py"):
    src = open(os.path.join(R, name)).read()
    cells.append(code("%%writefile /kaggle/working/solution/" + name + "\n" + src))
cells += [
    code("!chmod +x /kaggle/working/solution/run.sh && ls -la /kaggle/working/solution"),
    md("## Harness\n\nThe score and the results table are in /kaggle/working/stand-out/score.md."),
    code("!bash /kaggle/working/stand/run_stand.sh /kaggle/working/solution /kaggle/working/stand-out\n"
         "print(open('/kaggle/working/stand-out/score.md').read())"),
    code("!du -sh /kaggle/working/stand-out/* && tail -5 /kaggle/working/stand-out/solution.log"),
]
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
      "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
for c in nb["cells"]:
    s = c["source"]
    c["source"] = s.splitlines(keepends=True)
json.dump(nb, open(out, "w"), indent=1)
print("wrote", out, len(cells), "cells")
