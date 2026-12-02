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
MB_TOKENS = int(os.environ.get("MLORA_MB_TOKENS", "2304"))         # padded tokens per micro-batch (memory)
MB_COST_ROWS = float(os.environ.get("MLORA_MB_OVERHEAD_TOK", "600"))  # per-micro-batch overhead in token units
FAST_MAXJOBS = int(os.environ.get("MLORA_FAST_MAXJOBS", "1000000"))  # job cap for steps with a fast job (off: rejected)
CE_CHUNK = 1024
INIT_SCALE = 2.0 ** 14


# LoRA groups: modules that share an input are fused into one base GEMM and one LoRA-A GEMM.
GROUPS = (("qkv", ("q_proj", "k_proj", "v_proj")), ("o", ("o_proj",)), ("gu", ("gate_proj", "up_proj")),
          ("down", ("down_proj",)))
MOD2G = {name: (g, m) for g, names in GROUPS for m, name in enumerate(names)}


class GatherBmm(torch.autograd.Function):
    """out[b] = x[b] @ w[idx[b]]^T for a stack w of per-job weights. The per-row weight copies are not kept for
    backward (they are gathered again), so memory stays at the stack size whatever the number of rows."""

    @staticmethod
    def forward(ctx, x, w, idx):
        ctx.save_for_backward(x, w, idx)
        return torch.bmm(x, w.index_select(0, idx).transpose(1, 2))

    @staticmethod
    def backward(ctx, g):
        x, w, idx = ctx.saved_tensors
        wr = w.index_select(0, idx)
        dx = torch.bmm(g, wr.to(g.dtype)) if ctx.needs_input_grad[0] else None
        dwr = torch.bmm(g.transpose(1, 2), x.to(g.dtype))
        dw = torch.zeros_like(w).index_add_(0, idx, dwr.to(w.dtype))
        return dx, dw, None


def rms(x, w, eps):
    x32 = x.float()
    x32 = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + eps)
    return w * x32.to(x.dtype)


def rot_half(x):
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


class LeanQwen3:
    """Qwen3 decoder forward written out by hand on the frozen HF weights: fused QKV and gate/up GEMMs, GQA heads
    repeated before SDPA (so the memory-efficient kernel runs on T4 instead of the fp32 math path), and per-row-segment
    LoRA deltas added out of place."""

    def __init__(self, hf):
        m = hf.model
        cfg = hf.config
        self.embed = m.embed_tokens.weight
        self.norm_w, self.norm_eps = m.norm.weight, m.norm.variance_epsilon
        self.nh, self.nkv = cfg.num_attention_heads, cfg.num_key_value_heads
        self.hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // self.nh
        self.rotary = m.rotary_emb
        self.layers = []
        for layer in m.layers:
            a, f = layer.self_attn, layer.mlp
            L = {"ln1": layer.input_layernorm.weight, "eps1": layer.input_layernorm.variance_epsilon,
                 "ln2": layer.post_attention_layernorm.weight, "eps2": layer.post_attention_layernorm.variance_epsilon,
                 "qn": a.q_norm.weight, "qeps": a.q_norm.variance_epsilon,
                 "kn": a.k_norm.weight, "keps": a.k_norm.variance_epsilon,
                 "qkv": torch.cat([a.q_proj.weight, a.k_proj.weight, a.v_proj.weight], 0).contiguous(),
                 "o": a.o_proj.weight, "gu": torch.cat([f.gate_proj.weight, f.up_proj.weight], 0).contiguous(),
                 "down": f.down_proj.weight}
            for lin in (a.q_proj, a.k_proj, a.v_proj, a.o_proj, f.gate_proj, f.up_proj, f.down_proj):
                assert lin.bias is None
            self.layers.append(L)
        self.qd, self.kd = self.nh * self.hd, self.nkv * self.hd
        self.inter = layers_inter = m.layers[0].mlp.gate_proj.weight.shape[0]
        self.shapes = {"q_proj": (cfg.hidden_size, self.qd), "k_proj": (cfg.hidden_size, self.kd),
                       "v_proj": (cfg.hidden_size, self.kd), "o_proj": (self.qd, cfg.hidden_size),
                       "gate_proj": (cfg.hidden_size, layers_inter), "up_proj": (cfg.hidden_size, layers_inter),
                       "down_proj": (layers_inter, cfg.hidden_size)}

    def lora(self, y, x, li, g, st):
        """Adds the LoRA deltas of every job in the micro-batch: row b uses the weights of job st["idx"][b]."""
        if not st or g not in st:
            return y
        ent = st[g]
        R = ent["R"]
        if st["J"] == 1:
            xa = F.linear(x, ent["A"][li][0]) * st["scale1"]
        else:
            xa = GatherBmm.apply(x, ent["A"][li], st["idx"]) * st["scale_rows"]
        outs = []
        for m, (bst, out_m) in enumerate(ent["B"]):
            if bst is None:
                outs.append(y.new_zeros(y.shape[:-1] + (out_m,)))
                continue
            xm = xa[..., m * R:(m + 1) * R] if len(ent["B"]) > 1 else xa
            outs.append(F.linear(xm, bst[li][0]) if st["J"] == 1 else GatherBmm.apply(xm, bst[li], st["idx"]))
        return y + (torch.cat(outs, -1) if len(outs) > 1 else outs[0])

    def forward(self, ids, st):
        B, T = ids.shape
        x = F.embedding(ids, self.embed)
        pos = torch.arange(T, device=ids.device)[None]
        cos, sin = self.rotary(x, pos)
        cos, sin = cos[:, None], sin[:, None]          # [1,1,T,hd]
        rep = self.nh // self.nkv
        for li, L in enumerate(self.layers):
            h = rms(x, L["ln1"], L["eps1"])
            qkv = self.lora(F.linear(h, L["qkv"]), h, li, "qkv", st)
            q, k, v = qkv.split((self.qd, self.kd, self.kd), dim=-1)
            q = rms(q.view(B, T, self.nh, self.hd), L["qn"], L["qeps"]).transpose(1, 2)
            k = rms(k.view(B, T, self.nkv, self.hd), L["kn"], L["keps"]).transpose(1, 2)
            v = v.view(B, T, self.nkv, self.hd).transpose(1, 2)
            q = q * cos + rot_half(q) * sin
            k = k * cos + rot_half(k) * sin
            if rep > 1:
                k = k[:, :, None].expand(B, self.nkv, rep, T, self.hd).reshape(B, self.nh, T, self.hd)
                v = v[:, :, None].expand(B, self.nkv, rep, T, self.hd).reshape(B, self.nh, T, self.hd)
            att = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=self.hd ** -0.5)
            att = att.transpose(1, 2).reshape(B, T, self.qd)
            x = x + self.lora(F.linear(att, L["o"]), att, li, "o", st)
            h = rms(x, L["ln2"], L["eps2"])
            gu = self.lora(F.linear(h, L["gu"]), h, li, "gu", st)
            gt, up = gu.chunk(2, dim=-1)
            a = F.silu(gt) * up
            x = x + self.lora(F.linear(a, L["down"]), a, li, "down", st)
        return rms(x, self.norm_w, self.norm_eps)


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
        self.A = {}       # group -> fp32 [n_layers, n_modules, r, in]; rows of untargeted modules stay 0
        self.B = {}       # module -> fp32 [n_layers, out, r]
        self.plist = []
        self.opt = None

    def init_params(self, shapes, n_layers):
        g = torch.Generator(device="cpu")
        g.manual_seed(self.seed)
        A = {gn: torch.zeros(n_layers, len(names), self.r, shapes[names[0]][0]) for gn, names in GROUPS
             if any(n in self.targets for n in names)}
        for li in range(n_layers):
            for name in ALL:
                if name not in self.targets:
                    continue
                fin = shapes[name][0]
                a = torch.empty(self.r, fin)
                bound = 1.0 / math.sqrt(fin)  # kaiming_uniform_(a=sqrt(5)) as in PEFT / nn.Linear
                a.uniform_(-bound, bound, generator=g)
                gn, m = MOD2G[name]
                A[gn][li, m] = a
        self.A = {gn: nn.Parameter(t.to(self.dev)) for gn, t in A.items()}
        self.B = {name: nn.Parameter(torch.zeros(n_layers, shapes[name][1], self.r, device=self.dev))
                  for name in ALL if name in self.targets}
        self.plist = list(self.A.values()) + list(self.B.values())
        self.opt = torch.optim.AdamW(self.plist, lr=self.lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01,
                                     fused=self.dev.type == "cuda", foreach=None if self.dev.type == "cuda" else True)

    def step_rows(self):
        return self.plan[self.done]

    def step_tokens(self):
        return sum(len(self.rows[i][0]) for i in self.plan[self.done])

    def release(self):
        self.A, self.B, self.plist, self.opt, self.rows = {}, {}, [], None, None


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
        hf = AutoModelForCausalLM.from_pretrained(model_path, dtype=self.dtype).to(self.dev).eval()
        tok = AutoTokenizer.from_pretrained(model_path)
        self.pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
        for p in hf.parameters():
            p.requires_grad_(False)
        self.lean = LeanQwen3(hf)
        self.n_layers = len(self.lean.layers)
        self.shapes = self.lean.shapes
        self.W = hf.lm_head.weight
        self.H = self.W.shape[1]
        for layer in hf.model.layers:  # the fused copies replace the per-projection weights
            for mod in (layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj, layer.mlp.gate_proj,
                        layer.mlp.up_proj):
                mod.weight = None
        self.hf = hf
        if self.cuda:
            torch.cuda.empty_cache()
        self.zcache = {}
        self.jobs = {}
        self.stats = {"steps": 0, "rows": 0, "tokens": 0, "padded": 0, "redo": 0, "mb": 0, "busy_s": 0.0}

    # ------------------------------------------------------------ forward / loss
    def _zeros(self, key, shape):
        t = self.zcache.get(key)
        if t is None:
            t = self.zcache[key] = torch.zeros(shape, device=self.dev)
        return t

    def make_state(self, jobs, idx):
        """Stacks the LoRA weights of the micro-batch's jobs (ranks padded to the largest) for the forward pass.
        jobs: list of Job; idx: np array, row -> position in jobs."""
        J, nL = len(jobs), self.n_layers
        dt = self.dtype
        st = {"J": J, "scale1": jobs[0].scaling}
        if J > 1:
            st["idx"] = torch.from_numpy(np.asarray(idx, dtype=np.int64)).to(self.dev, non_blocking=True)
            sc = torch.tensor([j.scaling for j in jobs], dtype=torch.float32)[torch.from_numpy(np.asarray(idx))]
            st["scale_rows"] = sc.to(self.dev, dt).view(-1, 1, 1)
        for gn, names in GROUPS:
            have = [j for j in jobs if gn in j.A]
            if not have:
                continue
            R = max(j.r for j in have)
            fin = self.shapes[names[0]][0]
            As = []
            for j in jobs:
                a = j.A.get(gn)
                if a is None:
                    a = self._zeros(("A", gn, R), (nL, len(names), R, fin))
                elif j.r < R:
                    a = F.pad(a, (0, 0, 0, R - j.r))
                As.append(a)
            a_st = (torch.stack(As) if J > 1 else As[0][None]).to(dt).reshape(J, nL, len(names) * R, fin).unbind(1)
            bents = []
            for name in names:
                fout = self.shapes[name][1]
                if not any(name in j.B for j in jobs):
                    bents.append((None, fout))
                    continue
                Bs = []
                for j in jobs:
                    b = j.B.get(name)
                    if b is None:
                        b = self._zeros(("B", name, R), (nL, fout, R))
                    elif j.r < R:
                        b = F.pad(b, (0, R - j.r))
                    Bs.append(b)
                bents.append(((torch.stack(Bs) if J > 1 else Bs[0][None]).to(dt).unbind(1), fout))
            st[gn] = {"A": a_st, "B": bents, "R": R}
        return st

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
        sel, tgt, wts, jts = [], [], [], []
        mjobs, ridx = [], []
        for b, (j, i, w) in enumerate(rows):
            x, pos, t = j.rows[i]
            ids[b, :len(x)] = x
            sel.append(pos.astype(np.int64) + b * L)
            tgt.append(t)
            wts.append(np.full(len(pos), w, dtype=np.float32))
            jts.append(np.full(len(pos), slot_of[j.id], dtype=np.int64))
            if not mjobs or mjobs[-1] is not j:
                mjobs.append(j)
            ridx.append(len(mjobs) - 1)
        dev = self.dev
        ids_t = torch.from_numpy(ids).to(dev, non_blocking=True)
        sel_t = torch.from_numpy(np.concatenate(sel)).to(dev, non_blocking=True)
        tgt_t = torch.from_numpy(np.concatenate(tgt)).to(dev, non_blocking=True)
        w_t = torch.from_numpy(np.concatenate(wts)).to(dev, non_blocking=True)
        jt_t = torch.from_numpy(np.concatenate(jts)).to(dev, non_blocking=True)
        try:
            with torch.autocast(dev.type, dtype=torch.float16, enabled=self.cuda):
                st = self.make_state(mjobs, ridx)
                hs = self.lean.forward(ids_t, st)
                h = hs.reshape(-1, self.H).index_select(0, sel_t)
                total, per = 0.0, torch.zeros(k, device=dev)
                for c in range(0, h.shape[0], CE_CHUNK):
                    s_, p_ = checkpoint(self._ce_chunk, h[c:c + CE_CHUNK], tgt_t[c:c + CE_CHUNK], w_t[c:c + CE_CHUNK],
                                        jt_t[c:c + CE_CHUNK], k, use_reentrant=False)
                    total = total + s_
                    per = per + p_
            total.backward()
        finally:
            st = None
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
        A16 = {gn: a.detach().to(torch.float16).cpu() for gn, a in j.A.items()}
        for name, b in j.B.items():
            gn, m = MOD2G[name]
            b16 = b.detach().to(torch.float16).cpu()
            mod = "self_attn" if name in ATTN else "mlp"
            for li in range(self.n_layers):
                pre = f"base_model.model.model.layers.{li}.{mod}.{name}"
                sd[pre + ".lora_A.weight"] = A16[gn][li, m].contiguous()
                sd[pre + ".lora_B.weight"] = b16[li].contiguous()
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
        """Fast jobs always step; batch jobs fill the step up to a token budget. With a fast job in the step the
        budget and the number of jobs are capped so the fast job's steps stay short."""
        act = sorted(self.jobs.values(), key=lambda j: (j.tier != "fast", j.arrival))
        has_fast = act and act[0].tier == "fast"
        budget = FAST_BUDGET if has_fast else STEP_BUDGET
        maxj = FAST_MAXJOBS if has_fast else 1 << 30
        out, tok = [], 0
        for j in act:
            t = j.step_tokens()
            if j.tier != "fast" and out and (tok + t > budget or len(out) >= maxj):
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
    for _ in range(2):
        sel = [j for j in tr.jobs.values() if j.done < j.total_steps]
        tr.train_step(sel)
    # a full-size micro-batch for the allocator
    big = fake("w5", 6, MB_TOKENS // 6, 6, 64, list(ALL))
    tr.add(big)
    tr.train_step([tr.jobs["w5"]])
    for j in list(tr.jobs.values()):
        j.release()
    tr.jobs.clear()
    bench = {}
    if os.environ.get("MLORA_BENCH"):
        for (n, ln, r) in ((1, 200, 16), (2, 300, 16), (8, 200, 16), (8, 400, 16), (16, 256, 16), (8, 512, 64)):
            tr.add(fake("b", n * 4, ln, n, r, list(ALL)))
            jb = tr.jobs["b"]
            tr.train_step([jb])
            if tr.cuda:
                torch.cuda.synchronize(tr.dev)
            t1 = time.time()
            for _ in range(3):
                tr.train_step([jb])
            if tr.cuda:
                torch.cuda.synchronize(tr.dev)
            bench[f"{n}x{ln}r{r}"] = round((time.time() - t1) / 3, 4)
            jb.release()
            tr.jobs.clear()
        # 4 jobs of 1x200 in one shared step
        for q in range(4):
            tr.add(fake(f"s{q}", 8, 200, 1, 16, list(ALL)))
        sel = list(tr.jobs.values())
        tr.train_step(sel)
        if tr.cuda:
            torch.cuda.synchronize(tr.dev)
        t1 = time.time()
        for _ in range(3):
            tr.train_step(sel)
        if tr.cuda:
            torch.cuda.synchronize(tr.dev)
        bench["4jobs_1x200"] = round((time.time() - t1) / 3, 4)
        for j in sel:
            j.release()
        tr.jobs.clear()
    tr.bench = bench
    tr.stats = {k: 0 for k in tr.stats}
    tr.stats["busy_s"] = 0.0
    mem = torch.cuda.max_memory_allocated(tr.dev) / 2 ** 30 if tr.cuda else 0
    return time.time() - t0, mem


def main(gpu, model_path, inq, outq, adir):
    try:
        torch.set_num_threads(1)
        tr = Trainer(gpu, model_path, outq, adir)
        wt, mem = warmup(tr)
        outq.put(("ready", gpu, {"warmup_s": round(wt, 1), "peak_gb": round(mem, 2), "bench": getattr(tr, "bench", {})}))
        tr.loop(inq)
    except Exception:
        outq.put(("fatal", gpu, traceback.format_exc()[-4000:]))
