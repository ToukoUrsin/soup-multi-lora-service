import base64, glob, json, os, shutil, signal, subprocess, sys, time, urllib.request
MODE = "__MODE__"
FILES = __FILES__
ENV = __ENV__
os.environ.update(ENV)
W = "/kaggle/working"

def sh(c, check=False):
    print("$", c, flush=True)
    r = subprocess.run(c, shell=True)
    if check and r.returncode:
        raise SystemExit(f"failed: {c}")
    return r.returncode

kit = os.path.dirname(glob.glob("/kaggle/input/**/run_stand.sh", recursive=True)[0])
shutil.copytree(kit, W + "/stand", dirs_exist_ok=True)
print("kit", kit, flush=True)
sh("pip install -q 'soup-cli[train]==0.78.0' 2>&1 | tail -2")
sh("pip uninstall -y -q torchao")
SOL = W + "/solution"
os.makedirs(SOL, exist_ok=True)
for n, b in FILES.items():
    open(os.path.join(SOL, n), "wb").write(base64.b64decode(b))
sh("pip list 2>/dev/null | grep -iE '^(torch|transformers|peft|accelerate|safetensors|soup-cli|numpy|trl|tokenizers|huggingface-hub) '")
sh("nvidia-smi --query-gpu=name,memory.total --format=csv; nproc; free -g")

def wait_ready(t=300, p=None):
    t0 = time.time()
    while time.time() - t0 < t:
        if p is not None and p.poll() is not None:
            return None
        try:
            urllib.request.urlopen("http://127.0.0.1:8000/v1/stats", timeout=2).read()
            return time.time() - t0
        except Exception:
            time.sleep(2)
    return None

ok = True
if MODE in ("quick", "quickfull"):
    p = subprocess.Popen(f"cd {SOL} && exec bash run.sh > {W}/quick-solution.log 2>&1", shell=True, start_new_session=True)
    rt = wait_ready(p=p)
    print("ready after", rt, flush=True)
    if rt is None:
        sh(f"tail -80 {W}/quick-solution.log")
        raise SystemExit(1)
    st = W + "/stand"
    sh(f"cd {st} && python fake_ref.py Qwen/Qwen3-0.6B {W}/ref-quick.json")
    sh(f"cd {st} && python stand_drive.py --reference {W}/ref-quick.json --out {W}/quick --quick")
    sh(f"curl -s http://127.0.0.1:8000/v1/stats; echo")
    os.killpg(p.pid, signal.SIGTERM); time.sleep(5)
    try:
        os.killpg(p.pid, signal.SIGKILL)
    except Exception:
        pass
    sh(f"tail -40 {W}/quick-solution.log")
    sh(f"cd {st} && python stand_quality.py --drive {W}/quick --reference {W}/ref-quick.json --quick")
    d = json.load(open(W + "/quick/drive.json"))
    print("API", json.dumps(d["api_checks"]), flush=True)
    for n, s in d["scenarios"].items():
        print(n, json.dumps({k: s["metrics"][k] for k in ("n_jobs", "n_done", "makespan_s")}), flush=True)
    q = json.load(open(W + "/quick/quality.json"))
    print("QUALITY", json.dumps({k: {"loss": v.get("loss"), "base": v.get("base_loss"), "err": v.get("error", "")[-300:]} for k, v in q["per_job"].items()}), flush=True)
    ok = bool(d["api_checks"].get("pass")) and not q["not_delivered"] and all("loss" in v for v in q["per_job"].values())
    print("QUICK OK", ok, flush=True)
if MODE in ("full", "quickfull") and ok:
    shutil.rmtree(W + "/stand-out", ignore_errors=True)
    sh(f"bash {W}/stand/run_stand.sh {SOL} {W}/stand-out")
    sh(f"cat {W}/stand-out/score.md")
    sh(f"tail -60 {W}/stand-out/solution.log")
    sh(f"rm -rf {W}/stand-out/drive/adapters {W}/stand-out/iso/adapters {W}/quick/adapters")
