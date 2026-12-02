import os, sys, time, json, subprocess
subprocess.run("pip install -q 'soup-cli[train]==0.78.0' 2>&1 | tail -1; pip uninstall -y -q torchao", shell=True)
import base64
FILES = __FILES__
os.makedirs("/kaggle/working/sol", exist_ok=True)
for n, b in FILES.items():
    open(os.path.join("/kaggle/working/sol", n), "wb").write(base64.b64decode(b))
sys.path.insert(0, "/kaggle/working/sol")
import numpy as np, torch
from huggingface_hub import snapshot_download
mp_ = snapshot_download("Qwen/Qwen3-0.6B")
import worker as Wk
import queue
tr = Wk.Trainer(0, mp_, queue.Queue(), "/tmp")
print("attn impl lean", flush=True)
rng = np.random.default_rng(0)
def fake(jid, n, ln, bs, r, targets):
    rows = []
    for _ in range(n):
        ids = rng.integers(100, 50000, size=ln).astype(np.int32)
        pos = np.arange(ln // 2, ln - 1, dtype=np.int32)
        rows.append((ids, pos, ids[pos + 1].astype(np.int64)))
    return {"id": jid, "tier": "batch", "arrival": 0.0, "lora": {"r": r, "alpha": 2 * r, "targets": targets},
            "train": {"lr": 1e-4, "epochs": 1, "batch_size": bs, "seed": 1}, "rows": rows, "cfg": "{}"}
def timeit(f, n=3):
    f(); torch.cuda.synchronize()
    t = time.time()
    for _ in range(n): f()
    torch.cuda.synchronize()
    return (time.time() - t) / n
tr.add(fake("a", 400, 400, 8, 16, list(Wk.ALL)))
ja = tr.jobs["a"]
print("step 8x400", timeit(lambda: tr.train_step([ja])), flush=True)
for (n, ln) in ((1, 200), (2, 300), (8, 200), (16, 128), (2, 1024), (4, 512)):
    tr.add(fake("t", n * 8, ln, n, 16, list(Wk.ALL)))
    jt = tr.jobs["t"]
    print("step", n, "x", ln, round(timeit(lambda: tr.train_step([jt])), 4), flush=True)
    jt.release(); del tr.jobs["t"]
js = []
for q in range(6):
    tr.add(fake(f"s{q}", 16, 200, 1, 16, list(Wk.ALL))); js.append(tr.jobs[f"s{q}"])
for k in (1, 2, 4, 6):
    print("shared", k, "jobs 1x200", round(timeit(lambda: tr.train_step(js[:k])), 4), flush=True)
for j in js: j.release()
for q in range(6): del tr.jobs[f"s{q}"]
print("peak GB", torch.cuda.max_memory_allocated() / 2**30, flush=True)
# forward only, no grad
ids = torch.randint(100, 50000, (8, 400), device="cuda")
def fwd():
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        tr.lean.forward(ids, ())
print("fwd nograd base 8x400", timeit(fwd), flush=True)
def fwd_lora():
    Wk.CTX.segs = ((0, 8, ja),); ja.build_groups(tr.n_layers)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        tr.lean.forward(ids, Wk.CTX.segs)
    Wk.CTX.segs = ()
print("fwd nograd lora 8x400", timeit(fwd_lora), flush=True)
def fb_lora():
    Wk.CTX.segs = ((0, 8, ja),); ja.build_groups(tr.n_layers)
    with torch.autocast("cuda", dtype=torch.float16):
        h = tr.lean.forward(ids, Wk.CTX.segs)
    h.float().pow(2).mean().backward()
    Wk.CTX.segs = ()
    for p in ja.plist: p.grad = None
print("fwd+bwd lora (no CE) 8x400", timeit(fb_lora), flush=True)
def fwd_noac():
    with torch.no_grad():
        tr.lean.forward(ids, ())
print("fwd nograd no-autocast base", timeit(fwd_noac), flush=True)
x = torch.randn(3200, 1024, device="cuda", dtype=torch.float16); w = torch.randn(3072, 1024, device="cuda", dtype=torch.float16)
def mm():
    for _ in range(10): torch.nn.functional.linear(x, w)
t = timeit(mm); print("gemm 3200x1024x3072 TFLOPS", 10 * 2 * 3200 * 1024 * 3072 / t / 1e12, flush=True)
from torch.profiler import profile, ProfilerActivity
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
    tr.train_step([ja]); torch.cuda.synchronize()
print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=30), flush=True)
print(prof.key_averages().table(sort_by="cpu_time_total", row_limit=25), flush=True)
print("nvidia-smi", flush=True)
subprocess.run("nvidia-smi --query-gpu=clocks.sm,clocks.max.sm,power.draw,temperature.gpu --format=csv", shell=True)
