"""GPU worker: one process per GPU. Keeps the frozen fp16 Qwen3-0.6B resident and trains the LoRA adapters of
several jobs in shared steps: the rows of every job in a step go through one forward/backward of the base model,
and each row passes only through the LoRA weights of its own job (per-row segments).
"""
import math
import os
import queue
import random
import tarfile
import io
import json
import time
import traceback

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

ATTN = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP = ("gate_proj", "up_proj", "down_proj")
ALL = ATTN + MLP

STEP_BUDGET = int(os.environ.get("MLORA_STEP_BUDGET", "4096"))     # real tokens of all jobs in one shared step
FAST_BUDGET = int(os.environ.get("MLORA_FAST_BUDGET", "2048"))     # when a fast job is in the step
MB_TOKENS = int(os.environ.get("MLORA_MB_TOKENS", "6144"))         # padded tokens per micro-batch (memory)
MB_COST_ROWS = float(os.environ.get("MLORA_MB_OVERHEAD_TOK", "1500"))  # per-micro-batch overhead in token units
CE_CHUNK = 1024
INIT_SCALE = 2.0 ** 14


class Ctx:
    segs = ()   # tuple of (start_row, end_row, job) for the current micro-batch


CTX = Ctx()


class LoraLinear(nn.Module):
    """Frozen base Linear plus per-row-segment LoRA deltas."""

    def __init__(self, base, key):
        super().__init__()
        self.base = base
        self.key = key

    def forward(self, x):
        y = self.base(x)
        for s, e, job in CTX.segs:
            ab = job.params.get(self.key)
            if ab is None:
                continue
            a, b = ab
            d = F.linear(F.linear(x[s:e], a) * job.scaling, b)
            y[s:e] += d
        return y


class Job:
    def __init__(self, msg, dev):
        self.id = msg["id"]
        self.tier = msg["tier"]
        self.arrival = msg["arrival"]
        lo, tr = msg["lora"], msg["train"]
        self.r, self.alpha, self.targets = int(lo["r"]), float(lo["alpha"]), list(lo["targets"])
        self.scaling = self.alpha / self.r
        self.lr, self.epochs, self.bs = float(tr["lr"]), int(tr["epochs"]), int(tr["batch_size"])
        self.seed = int(tr["seed"])
        self.rows = msg["rows"]          # list of (ids np.int32, pos np.int32, tgt np.int64)
        n = len(self.rows)
        self.steps_per_epoch = math.ceil(n / self.bs)
        self.total_steps = self.steps_per_epoch * self.epochs
        rng = random.Random(self.seed)
        self.plan = []                   # list of lists of example indices, one per optimizer step
        for _ in range(self.epochs):
            perm = list(range(n))
            rng.shuffle(perm)
            for k in range(0, n, self.bs):
                self.plan.append(perm[k:k + self.bs])
        self.done = 0
        self.loss = None
        self.scale = INIT_SCALE
        self.good = 0
        self.dev = dev
        self.params = {}
        self.plist = []
        self.opt = None

    def init_params(self, shapes, n_layers):
        g = torch.Generator(device="cpu")
        g.manual_seed(self.seed)
        for li in range(n_layers):
            for name in ALL:
                if name not in self.targets:
                    continue
                fin, fout = shapes[name]
                a = torch.empty(self.r, fin)
                bound = 1.0 / math.sqrt(fin)  # kaiming_uniform_(a=sqrt(5)) as in PEFT / nn.Linear
                a.uniform_(-bound, bound, generator=g)
                a = nn.Parameter(a.to(self.dev))
                b = nn.Parameter(torch.zeros(fout, self.r, device=self.dev))
                self.params[(li, name)] = (a, b)
                self.plist += [a, b]
        self.opt = torch.optim.AdamW(self.plist, lr=self.lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01,
                                     fused=self.dev.type == "cuda", foreach=None if self.dev.type == "cuda" else True)

    def step_rows(self):
        return self.plan[self.done]

    def step_tokens(self):
        return sum(len(self.rows[i][0]) for i in self.plan[self.done])

    def release(self):
        self.params, self.plist, self.opt, self.rows = {}, [], None, None


def plan_microbatches(lens):
    """Split rows (sorted by length) into contiguous groups; cost = overhead + padded tokens; padded <= MB_TOKENS."""
    n = len(lens)
    best = [0.0] + [math.inf] * n
    cut = [0] * (n + 1)
    for j in range(1, n + 1):
        mx = 0
        for i in range(j - 1, -1, -1):
            mx = max(mx, lens[i])
            if (j - i) * mx > MB_TOKENS and j - i > 1:
                break
            c = best[i] + MB_COST_ROWS + (j - i) * mx
            if c < best[j]:
                best[j], cut[j] = c, i
    groups, j = [], n
    while j > 0:
        groups.append((cut[j], j))
        j = cut[j]
    return groups[::-1]


class Trainer:
    def __init__(self, gpu, model_path, outq, adir):
        self.gpu = gpu
        self.dev = torch.device(f"cuda:{gpu}") if torch.cuda.is_available() else torch.device("cpu")
        if self.dev.type == "cuda":
            torch.cuda.set_device(self.dev)
        self.cuda = self.dev.type == "cuda"
        self.dtype = torch.float16 if self.cuda else torch.float32
        self.outq, self.adir = outq, adir
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.model = AutoModelForCausalLM.from_pretrained(model_path, dtype=self.dtype).to(self.dev).eval()
        tok = AutoTokenizer.from_pretrained(model_path)
        self.pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.layers = self.model.model.layers
        self.n_layers = len(self.layers)
        self.shapes = {}
        for li, layer in enumerate(self.layers):
            for name in ALL:
                parent = layer.self_attn if name in ATTN else layer.mlp
                lin = getattr(parent, name)
                self.shapes[name] = (lin.in_features, lin.out_features)
                setattr(parent, name, LoraLinear(lin, (li, name)))
        self.W = self.model.lm_head.weight
        self.H = self.W.shape[1]
        self.jobs = {}
        self.stats = {"steps": 0, "rows": 0, "tokens": 0, "padded": 0, "redo": 0, "mb": 0, "busy_s": 0.0}

    # ------------------------------------------------------------ forward / loss
    def _ce_chunk(self, h, t, w, jt, k):
        lg = F.linear(h, self.W).float()
        ce = F.cross_entropy(lg, t, reduction="none")
        cw = ce * w
        per = torch.zeros(k, device=h.device, dtype=torch.float32).index_add_(0, jt, ce.detach())
        return cw.sum(), per

    def run_microbatch(self, rows, slot_of, k):
        """rows: list of (job, example_idx, weight) sorted by job slot. Returns per-slot CE sums (detached)."""
        L = max(len(j.rows[i][0]) for j, i, _ in rows)
        B = len(rows)
        ids = np.full((B, L), self.pad_id, dtype=np.int64)
        sel, tgt, wts, jts, segs = [], [], [], [], []
        cur, start = None, 0
        for b, (j, i, w) in enumerate(rows):
            x, pos, t = j.rows[i]
            ids[b, :len(x)] = x
            sel.append(pos.astype(np.int64) + b * L)
            tgt.append(t)
            wts.append(np.full(len(pos), w, dtype=np.float32))
            jts.append(np.full(len(pos), slot_of[j.id], dtype=np.int64))
            if j is not cur:
                if cur is not None:
                    segs.append((start, b, cur))
                cur, start = j, b
        segs.append((start, B, cur))
        dev = self.dev
        ids_t = torch.from_numpy(ids).to(dev, non_blocking=True)
        sel_t = torch.from_numpy(np.concatenate(sel)).to(dev, non_blocking=True)
        tgt_t = torch.from_numpy(np.concatenate(tgt)).to(dev, non_blocking=True)
        w_t = torch.from_numpy(np.concatenate(wts)).to(dev, non_blocking=True)
        jt_t = torch.from_numpy(np.concatenate(jts)).to(dev, non_blocking=True)
        CTX.segs = tuple(segs)
        try:
            with torch.autocast(dev.type, dtype=torch.float16, enabled=self.cuda):
                hs = self.model.model(input_ids=ids_t, use_cache=False).last_hidden_state
                h = hs.reshape(-1, self.H).index_select(0, sel_t)
                total, per = 0.0, torch.zeros(k, device=dev)
                for c in range(0, h.shape[0], CE_CHUNK):
                    s_, p_ = checkpoint(self._ce_chunk, h[c:c + CE_CHUNK], tgt_t[c:c + CE_CHUNK], w_t[c:c + CE_CHUNK],
                                        jt_t[c:c + CE_CHUNK], k, use_reentrant=False)
                    total = total + s_
                    per = per + p_
            total.backward()
        finally:
            CTX.segs = ()
        self.stats["mb"] += 1
        self.stats["padded"] += B * L
        return per

    def train_step(self, jobs):
        """One optimizer step for every job in jobs (shared forward/backward)."""
        k = len(jobs)
        slot_of = {j.id: s for s, j in enumerate(jobs)}
        ntok = []
        rows = []
        for j in jobs:
            idx = j.step_rows()
            n = sum(len(j.rows[i][1]) for i in idx)
            ntok.append(n)
            w = j.scale / max(n, 1)
            rows += [(j, i, w) for i in idx]
        rows.sort(key=lambda r: len(r[0].rows[r[1]][0]))
        per = torch.zeros(k, device=self.dev)
        for a, b in plan_microbatches([len(j.rows[i][0]) for j, i, _ in rows]):
            grp = sorted(rows[a:b], key=lambda r: slot_of[r[0].id])
            per = per + self.run_microbatch(grp, slot_of, k)
        norms = []
        for j in jobs:
            gs = [p.grad if p.grad is not None else torch.zeros_like(p) for p in j.plist]
            for p, g in zip(j.plist, gs):
                p.grad = g
            norms.append(torch.linalg.vector_norm(torch.stack(torch._foreach_norm(gs))))
        vals = torch.stack([torch.stack(norms), per]).tolist()
        redo = []
        for s, j in enumerate(jobs):
            nrm, ce = vals[0][s], vals[1][s]
            if not math.isfinite(nrm) or not math.isfinite(ce):
                redo.append(j)
                for p in j.plist:
                    p.grad = None
                continue
            un = nrm / j.scale
            coef = min(1.0, 1.0 / (un + 1e-6)) / j.scale
            torch._foreach_mul_([p.grad for p in j.plist], coef)
            j.opt.step()
            j.opt.zero_grad(set_to_none=True)
            j.loss = ce / max(ntok[s], 1)
            j.done += 1
            j.good += 1
            if j.good >= 50 and j.scale < 2.0 ** 16:
                j.scale *= 2.0
                j.good = 0
        self.stats["steps"] += 1
        self.stats["rows"] += len(rows)
        self.stats["tokens"] += sum(len(j.rows[i][0]) for j, i, _ in rows)
        for j in redo:  # fp16 overflow in this job's own rows: lower its loss scale and repeat its step alone
            self.stats["redo"] += 1
            j.scale = max(j.scale / 8.0, 1.0 / 64)
            j.good = 0
            self.train_step([j])

    # ------------------------------------------------------------ export
    def export(self, j, cfg_json):
        sd = {}
        for (li, name), (a, b) in j.params.items():
            mod = "self_attn" if name in ATTN else "mlp"
            pre = f"base_model.model.model.layers.{li}.{mod}.{name}"
            sd[pre + ".lora_A.weight"] = a.detach().to(torch.float16).cpu().contiguous()
            sd[pre + ".lora_B.weight"] = b.detach().to(torch.float16).cpu().contiguous()
        from safetensors.torch import save
        blob = save(sd, metadata={"format": "pt"})
        path = os.path.join(self.adir, j.id + ".tar")
        tmp = path + ".part"
        with tarfile.open(tmp, "w") as tf:
            for name, data in (("adapter_config.json", cfg_json.encode()), ("adapter_model.safetensors", blob)):
                ti = tarfile.TarInfo(name)
                ti.size = len(data)
                ti.mtime = int(time.time())
                tf.addfile(ti, io.BytesIO(data))
        os.replace(tmp, path)
        return path

    # ------------------------------------------------------------ scheduling
    def pick(self):
        act = sorted(self.jobs.values(), key=lambda j: (j.tier != "fast", j.arrival))
        has_fast = act and act[0].tier == "fast"
        budget = FAST_BUDGET if has_fast else STEP_BUDGET
        out, tok = [], 0
        for j in act:
            t = j.step_tokens()
            if out and tok + t > budget and not (j.tier == "fast"):
                continue
            out.append(j)
            tok += t
        return out

    def add(self, msg):
        j = Job(msg, self.dev)
        j.init_params(self.shapes, self.n_layers)
        j.cfg = msg["cfg"]
        self.jobs[j.id] = j

    def loop(self, inq):
        while True:
            block = not self.jobs
            while True:
                try:
                    msg = inq.get(block=block, timeout=None if block else 0)
                except queue.Empty:
                    break
                block = False
                if msg is None:
                    return
                if msg.get("op") == "job":
                    try:
                        self.add(msg)
                    except Exception:
                        self.outq.put(("failed", self.gpu, msg["id"], traceback.format_exc()[-2000:]))
            if not self.jobs:
                continue
            sel = self.pick()
            t0 = time.time()
            try:
                self.train_step(sel)
            except Exception:
                tb = traceback.format_exc()[-3000:]
                # fall back: run each job alone (an OOM in a big shared step must not fail the jobs)
                if self.cuda:
                    torch.cuda.empty_cache()
                for j in sel:
                    for p in j.plist:
                        p.grad = None
                ok = True
                for j in sel:
                    try:
                        self.train_step([j])
                    except Exception:
                        ok = False
                        self.outq.put(("log", self.gpu, "single-step failure " + traceback.format_exc()[-2000:]))
                self.outq.put(("log", self.gpu, ("recovered " if ok else "") + tb))
            self.stats["busy_s"] += time.time() - t0
            prog = []
            for j in sel:
                prog.append((j.id, j.done, j.loss))
                if j.done >= j.total_steps:
                    path = self.export(j, j.cfg)
                    self.outq.put(("done", self.gpu, j.id, path, j.done, j.loss))
                    j.release()
                    del self.jobs[j.id]
            self.outq.put(("progress", self.gpu, prog, dict(self.stats)))


def warmup(tr):
    """Run a few steps on dummy jobs so kernels, allocator and autotuning are warm before readiness."""
    rng = np.random.default_rng(0)

    def fake(jid, n, ln, bs, r, targets, tier="batch"):
        rows = []
        for _ in range(n):
            L = int(ln)
            ids = rng.integers(100, 50000, size=L).astype(np.int32)
            pos = np.arange(L // 2, L - 1, dtype=np.int32)
            rows.append((ids, pos, ids[pos + 1].astype(np.int64)))
        return {"id": jid, "tier": tier, "arrival": 0.0, "lora": {"r": r, "alpha": 2 * r, "targets": targets},
                "train": {"lr": 1e-4, "epochs": 1, "batch_size": bs, "seed": 1}, "rows": rows, "cfg": "{}"}

    t0 = time.time()
    specs = [fake("w1", 16, 512, 8, 16, list(ALL)), fake("w2", 8, 1024, 2, 64, list(ALL)),
             fake("w3", 4, 200, 1, 8, ["q_proj", "v_proj"], "fast"), fake("w4", 8, 128, 4, 4, list(ATTN))]
    for s in specs:
        tr.add(s)
    for _ in range(3):
        sel = list(tr.jobs.values())
        tr.train_step(sel)
    # a full-size micro-batch for the allocator
    big = fake("w5", 6, MB_TOKENS // 6, 6, 64, list(ALL))
    tr.add(big)
    tr.train_step([tr.jobs["w5"]])
    for j in list(tr.jobs.values()):
        j.release()
    tr.jobs.clear()
    tr.stats = {k: 0 for k in tr.stats}
    tr.stats["busy_s"] = 0.0
    mem = torch.cuda.max_memory_allocated(tr.dev) / 2 ** 30 if tr.cuda else 0
    return time.time() - t0, mem


def main(gpu, model_path, inq, outq, adir):
    try:
        torch.set_num_threads(1)
        tr = Trainer(gpu, model_path, outq, adir)
        wt, mem = warmup(tr)
        outq.put(("ready", gpu, {"warmup_s": round(wt, 1), "peak_gb": round(mem, 2)}))
        tr.loop(inq)
    except Exception:
        outq.put(("fatal", gpu, traceback.format_exc()[-4000:]))
