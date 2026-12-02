"""Multi-LoRA fine-tuning service: HTTP API on 127.0.0.1:8000, a dispatcher, a tokenizer pool and one trainer
process per GPU (worker.py). Startup: download nothing (run.sh did), spawn workers, warm them up, then serve.
"""
import argparse
import concurrent.futures as cf
import json
import math
import multiprocessing as mp
import os
import secrets
import shutil
import sys
import tempfile
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

TARGET_NAMES = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
STEP_BUDGET = int(os.environ.get("MLORA_STEP_BUDGET", "4096"))


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------- tokenizer pool (separate processes)
_TOK = None


def _tok_init(model_path):
    global _TOK
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    from transformers import AutoTokenizer
    _TOK = AutoTokenizer.from_pretrained(model_path)


def _encode(examples, max_len):
    """Soup's own formatting and assistant-only labels (soup_cli 0.78.0), then the shifted loss targets."""
    from soup_cli.data.formats import format_to_messages
    from soup_cli.data.loss_mask import build_assistant_only_labels
    rows = []
    for ex in examples:
        m = format_to_messages(ex, "alpaca")
        out = build_assistant_only_labels(m["messages"], _TOK, max_length=max_len)
        ids = np.asarray(out["input_ids"], dtype=np.int32)
        lab = np.asarray(out["labels"], dtype=np.int64)
        pos = np.nonzero(lab[1:] != -100)[0].astype(np.int32)  # position p predicts token p+1
        rows.append((ids, pos, lab[1:][pos]))
    return rows


# ---------------------------------------------------------------- validation

def _is_int(x):
    return isinstance(x, int) and not isinstance(x, bool)


def _is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def validate(body):
    from soup_cli.data.formats import format_to_messages
    if not isinstance(body, dict):
        return "body must be an object"
    if body.get("tier") not in ("fast", "batch"):
        return "tier must be fast or batch"
    lo, tr, ex = body.get("lora"), body.get("train"), body.get("examples")
    if not isinstance(lo, dict) or not isinstance(tr, dict) or not isinstance(ex, list):
        return "lora, train and examples are required"
    if not _is_int(lo.get("r")) or not 1 <= lo["r"] <= 256:
        return "lora.r must be an integer 1..256"
    if not _is_num(lo.get("alpha", 2 * lo["r"])) or lo.get("alpha", 2 * lo["r"]) <= 0:
        return "lora.alpha must be positive"
    t = lo.get("targets")
    if not isinstance(t, list) or not t or any(x not in TARGET_NAMES for x in t):
        return "lora.targets must be a non-empty list of projection names"
    if not _is_num(tr.get("lr")) or not 0 < tr["lr"] <= 1e-2:
        return "train.lr out of range"
    if not _is_int(tr.get("epochs", 1)) or not 1 <= tr.get("epochs", 1) <= 20:
        return "train.epochs out of range"
    if not _is_int(tr.get("batch_size")) or not 1 <= tr["batch_size"] <= 256:
        return "train.batch_size out of range"
    if not _is_int(tr.get("max_len")) or not 8 <= tr["max_len"] <= 8192:
        return "train.max_len out of range"
    if not _is_int(tr.get("seed", 0)):
        return "train.seed must be an integer"
    if not 1 <= len(ex) <= 20000:
        return "examples must be a non-empty list"
    for e in ex:
        if not isinstance(e, dict) or not isinstance(e.get("instruction"), str) or not isinstance(e.get("output"), str):
            return "every example needs string instruction and output"
        if "input" in e and e["input"] is not None and not isinstance(e["input"], str):
            return "example input must be a string"
        if format_to_messages(e, "alpaca") is None:
            return "example cannot be formatted"
    return None


def lora_config_json(r, alpha, targets, model_name):
    from peft import LoraConfig
    cfg = LoraConfig(r=r, lora_alpha=alpha, target_modules=list(targets), lora_dropout=0.0, bias="none",
                     task_type="CAUSAL_LM", base_model_name_or_path=model_name)
    d = cfg.to_dict()
    try:
        import peft
        d.setdefault("peft_version", peft.__version__)
    except Exception:
        pass
    return json.dumps(d, default=lambda o: sorted(o) if isinstance(o, (set, frozenset)) else str(o), indent=1)


# ---------------------------------------------------------------- service state

class JobRec:
    __slots__ = ("id", "token", "tier", "arrival", "deadline", "status", "done_steps", "total_steps", "loss",
                 "done_at", "path", "gpu", "msg", "step_tok", "cost")

    def __init__(self, jid, token, tier, arrival, deadline, total_steps):
        self.id, self.token, self.tier, self.arrival, self.deadline = jid, token, tier, arrival, deadline
        self.status, self.done_steps, self.total_steps, self.loss, self.done_at = "queued", 0, total_steps, None, None
        self.path, self.gpu, self.msg, self.step_tok, self.cost = None, None, None, 0, 0.0


class Service:
    def __init__(self, model_path, model_name, n_gpu):
        self.model_path, self.model_name = model_path, model_name
        self.lock = threading.RLock()
        self.jobs = {}
        self.pending = []          # tokenized, not yet on a GPU
        self.n_gpu = n_gpu
        self.on_gpu = [dict() for _ in range(n_gpu)]  # gpu -> {job_id: JobRec}
        self.adir = tempfile.mkdtemp(prefix="mlora-adapters-")
        self.counters = {"posted": 0, "rejected": 0, "done": 0, "failed": 0, "downloads": 0}
        self.worker_stats = [{} for _ in range(n_gpu)]
        self.ctx = mp.get_context("spawn")
        self.outq = self.ctx.Queue()
        self.inqs = [self.ctx.Queue() for _ in range(n_gpu)]
        self.procs = []
        self.ready_info = {}
        self.pool = cf.ProcessPoolExecutor(max_workers=2, mp_context=self.ctx, initializer=_tok_init,
                                           initargs=(model_path,))
        self.t_start = time.time()

    def start_workers(self):
        import worker
        for g in range(self.n_gpu):
            p = self.ctx.Process(target=worker.main, args=(g, self.model_path, self.inqs[g], self.outq, self.adir),
                                 daemon=True)
            p.start()
            self.procs.append(p)
        # warm the tokenizer pool too
        futs = [self.pool.submit(_encode, [{"instruction": "hi", "output": "hello"}], 64) for _ in range(4)]
        for f in futs:
            f.result()
        while len(self.ready_info) < self.n_gpu:
            ev = self.outq.get()
            if ev[0] == "ready":
                self.ready_info[ev[1]] = ev[2]
                log("worker ready", ev[1], ev[2])
            elif ev[0] == "fatal":
                log("worker fatal", ev[1], ev[2])
                os._exit(1)
            else:
                log("startup event", ev[:2])
        threading.Thread(target=self.events, daemon=True).start()

    # ------------------------------------------------------------ API actions
    def post(self, body):
        err = validate(body)
        if err:
            with self.lock:
                self.counters["rejected"] += 1
            return 400, {"error": err}
        now = time.time()
        jid = secrets.token_hex(8)
        token = secrets.token_urlsafe(24)
        tr, lo = body["train"], body["lora"]
        n = len(body["examples"])
        total = math.ceil(n / tr["batch_size"]) * tr.get("epochs", 1)
        dl = now + (60.0 if body["tier"] == "fast" else 360.0)
        rec = JobRec(jid, token, body["tier"], now, dl, total)
        with self.lock:
            self.jobs[jid] = rec
            self.counters["posted"] += 1
        msg = {"op": "job", "id": jid, "tier": body["tier"], "arrival": now,
               "lora": {"r": lo["r"], "alpha": lo.get("alpha", 2 * lo["r"]), "targets": list(lo["targets"])},
               "train": {"lr": tr["lr"], "epochs": tr.get("epochs", 1), "batch_size": tr["batch_size"],
                         "seed": tr.get("seed", 0)},
               "cfg": lora_config_json(lo["r"], lo.get("alpha", 2 * lo["r"]), lo["targets"], self.model_name)}
        fut = self.pool.submit(_encode, body["examples"], tr["max_len"])
        fut.add_done_callback(lambda f, rec=rec, msg=msg: self._tokenized(rec, msg, f))
        return 200, {"job_id": jid, "token": token, "tier": body["tier"], "deadline": round(dl, 3)}

    def _tokenized(self, rec, msg, fut):
        try:
            rows = fut.result()
        except Exception:
            log("tokenize failed", rec.id, traceback.format_exc()[-1500:])
            with self.lock:
                rec.status = "failed"
                self.counters["failed"] += 1
            return
        msg["rows"] = rows
        toks = sum(len(r[0]) for r in rows)
        rec.msg = msg
        rec.step_tok = toks / max(1, math.ceil(len(rows) / msg["train"]["batch_size"]))
        rec.cost = toks * msg["train"]["epochs"]
        with self.lock:
            self.pending.append(rec)
            self.dispatch()

    def gpu_load(self, g):
        recs = self.on_gpu[g].values()
        return sum(r.step_tok for r in recs), sum(r.cost * (1 - r.done_steps / max(r.total_steps, 1)) for r in recs)

    def dispatch(self):
        """Fast jobs go to a GPU at once; batch jobs only when a GPU has room in its shared step, so the two GPUs
        stay balanced and a job never waits on a busy GPU while the other one is idle."""
        self.pending.sort(key=lambda r: (r.tier != "fast", r.arrival))
        keep = []
        for rec in self.pending:
            loads = [self.gpu_load(g) for g in range(self.n_gpu)]
            if rec.tier == "fast":
                fast_load = [sum(r.cost for r in self.on_gpu[g].values() if r.tier == "fast") for g in range(self.n_gpu)]
                g = min(range(self.n_gpu), key=lambda g: (fast_load[g], loads[g][1]))
            else:
                g = min(range(self.n_gpu), key=lambda g: (loads[g][0], loads[g][1]))
                if loads[g][0] > 0 and loads[g][0] + rec.step_tok > STEP_BUDGET:
                    keep.append(rec)
                    continue
            rec.gpu = g
            self.on_gpu[g][rec.id] = rec
            msg, rec.msg = rec.msg, None
            self.inqs[g].put(msg)
            if rec.status == "queued":
                rec.status = "running"
        self.pending = keep

    def events(self):
        while True:
            ev = self.outq.get()
            kind = ev[0]
            with self.lock:
                if kind == "progress":
                    _, g, prog, st = ev
                    self.worker_stats[g] = st
                    for jid, done, loss in prog:
                        r = self.jobs.get(jid)
                        if r and r.status != "done":
                            r.done_steps, r.loss = done, loss
                elif kind == "done":
                    _, g, jid, path, done, loss = ev
                    r = self.jobs.get(jid)
                    if r:
                        r.path, r.done_steps, r.loss = path, done, loss
                        r.status, r.done_at = "done", time.time()
                        self.on_gpu[g].pop(jid, None)
                        self.counters["done"] += 1
                        log(f"done {jid} {r.tier} gpu{g} steps {done} wall {r.done_at - r.arrival:.1f}s")
                    self.dispatch()
                elif kind == "failed":
                    _, g, jid, tb = ev
                    log("job failed", jid, tb)
                    r = self.jobs.get(jid)
                    if r:
                        r.status = "failed"
                        self.on_gpu[g].pop(jid, None)
                        self.counters["failed"] += 1
                    self.dispatch()
                elif kind in ("log", "fatal"):
                    log("worker", ev[1], kind, ev[2])

    def auth(self, jid, headers):
        h = headers.get("Authorization") or ""
        tok = h[7:].strip() if h.startswith("Bearer ") else None
        with self.lock:
            r = self.jobs.get(jid)
        if r is None or tok is None or not secrets.compare_digest(tok, r.token):
            return None
        return r

    def stats(self):
        with self.lock:
            st = {s: 0 for s in ("queued", "running", "done", "failed")}
            for r in self.jobs.values():
                st[r.status] = st.get(r.status, 0) + 1
            return {"ready": True, "uptime_s": round(time.time() - self.t_start, 1), "counters": dict(self.counters),
                    "jobs": st, "pending": len(self.pending), "workers": self.worker_stats, "warmup": self.ready_info}


SVC = None


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _send(self, code, obj=None, raw=None, ctype="application/json"):
        data = raw if raw is not None else json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _nf(self):
        self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path.rstrip("/") != "/v1/jobs":
            return self._nf()
        try:
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n) or b"null")
        except Exception:
            return self._send(400, {"error": "invalid json"})
        try:
            code, obj = SVC.post(body)
        except Exception:
            log("post error", traceback.format_exc()[-1500:])
            code, obj = 400, {"error": "invalid job"}
        self._send(code, obj)

    def do_GET(self):
        p = self.path.split("?")[0].rstrip("/")
        if p == "/v1/stats":
            return self._send(200, SVC.stats())
        parts = p.split("/")
        if len(parts) == 4 and parts[1] == "v1" and parts[2] == "jobs":
            r = SVC.auth(parts[3], self.headers)
            if r is None:
                return self._nf()
            return self._send(200, {"job_id": r.id, "status": r.status, "done_steps": r.done_steps,
                                    "total_steps": r.total_steps, "loss": r.loss, "done_at": r.done_at,
                                    "tier": r.tier})
        if len(parts) == 5 and parts[1] == "v1" and parts[2] == "jobs" and parts[4] == "adapter":
            r = SVC.auth(parts[3], self.headers)
            if r is None:
                return self._nf()
            if r.status != "done" or not r.path:
                return self._send(409, {"error": "adapter not ready", "status": r.status})
            with open(r.path, "rb") as f:
                data = f.read()
            with SVC.lock:
                SVC.counters["downloads"] += 1
            return self._send(200, raw=data, ctype="application/x-tar")
        return self._nf()


def main():
    global SVC
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--gpus", type=int, default=-1)
    args = ap.parse_args()
    from huggingface_hub import snapshot_download
    model_path = args.model if os.path.isdir(args.model) else snapshot_download(args.model)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    n = args.gpus if args.gpus > 0 else max(1, torch.cuda.device_count())
    log("model", model_path, "gpus", n, "torch", torch.__version__)
    SVC = Service(model_path, args.model, n)
    SVC.start_workers()
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    srv.daemon_threads = True
    log("serving on", args.port, "after", round(time.time() - SVC.t_start, 1), "s")
    srv.serve_forever()


if __name__ == "__main__":
    main()
