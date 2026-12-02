
import sys, os, json, queue, tarfile, io, tempfile, math
sys.path.insert(0, sys.argv[1])
import torch, numpy as np
torch.set_num_threads(4)
import worker as Wk
import torch.nn.functional as F
mp_ = sys.argv[2]
tr = Wk.Trainer(0, mp_, queue.Queue(), tempfile.mkdtemp())
from transformers import AutoModelForCausalLM
hf = AutoModelForCausalLM.from_pretrained(mp_, dtype=torch.float32).eval()
ids = torch.randint(100, 50000, (3, 37))
with torch.no_grad():
    a = tr.lean.forward(ids, ())
    b = hf.model(input_ids=ids).last_hidden_state
print("hidden maxdiff", (a - b).abs().max().item(), b.abs().max().item())
rng = np.random.default_rng(0)
def fake(jid, n, ln, bs, r, targets, seed):
    rows = []
    for _ in range(n):
        L = int(rng.integers(ln // 2, ln))
        x = rng.integers(100, 50000, size=L).astype(np.int32)
        pos = np.arange(L // 2, L - 1, dtype=np.int32)
        rows.append((x, pos, x[pos + 1].astype(np.int64)))
    return {"id": jid, "tier": "batch", "arrival": 0.0, "lora": {"r": r, "alpha": 2 * r, "targets": targets},
            "train": {"lr": 2e-2, "epochs": 1, "batch_size": bs, "seed": seed}, "rows": rows, "cfg": "{}"}
specs = [fake("j1", 12, 30, 4, 8, list(Wk.ALL), 1), fake("j2", 8, 20, 2, 4, ["q_proj", "v_proj"], 2),
         fake("j3", 6, 25, 3, 16, list(Wk.ATTN), 3)]
from server import lora_config_json
for s in specs:
    s["cfg"] = lora_config_json(s["lora"]["r"], s["lora"]["alpha"], s["lora"]["targets"], mp_)
    tr.add(s)
for _ in range(2):
    tr.train_step(list(tr.jobs.values()))
# shared-step equivalence: loss of j1 alone vs in shared step must match (fresh copies)
from peft import PeftModel
for jid in ("j1", "j2", "j3"):
    j = tr.jobs[jid]
    path = tr.export(j, j.cfg)
    d = tempfile.mkdtemp()
    with tarfile.open(path) as tf:
        names = tf.getnames(); tf.extractall(d)
    pm = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(mp_, dtype=torch.float32), d).eval()
    x, pos, tgt = j.rows[0]
    xi = torch.from_numpy(x.astype(np.int64))[None]
    with torch.no_grad():
        lg = pm(input_ids=xi).logits[0]
        ref = F.cross_entropy(lg[torch.from_numpy(pos.astype(np.int64))], torch.from_numpy(tgt)).item()
        h = tr.lean.forward(xi, tr.make_state([j], [0]))[0]
        mine = F.cross_entropy(F.linear(h[torch.from_numpy(pos.astype(np.int64))], tr.W), torch.from_numpy(tgt)).item()
        base = F.cross_entropy(hf(input_ids=xi).logits[0][torch.from_numpy(pos.astype(np.int64))], torch.from_numpy(tgt)).item()
    print(jid, names, "peft", ref, "mine(fp16-exported vs fp32 live)", mine, "base", base, flush=True)
# isolation: per-job grads identical whether alone or shared
tr2 = Wk.Trainer(0, mp_, queue.Queue(), tempfile.mkdtemp())
s1 = fake("k1", 8, 30, 4, 8, list(Wk.ALL), 5); s2 = fake("k2", 8, 30, 4, 8, list(Wk.ALL), 6)
s1["cfg"] = s2["cfg"] = "{}"
import copy
tr2.add(copy.deepcopy(s1)); tr2.train_step([tr2.jobs["k1"]]); tr2.train_step([tr2.jobs["k1"]])
alone = [p.detach().clone() for p in tr2.jobs["k1"].plist]
tr3 = Wk.Trainer(0, mp_, queue.Queue(), tempfile.mkdtemp())
tr3.add(copy.deepcopy(s1)); tr3.add(copy.deepcopy(s2))
for _ in range(2):
    tr3.train_step([tr3.jobs["k1"], tr3.jobs["k2"]])
shared = [p.detach() for p in tr3.jobs["k1"].plist]
print("alone vs shared max param diff", max((a - b).abs().max().item() for a, b in zip(alone, shared)))
print("done")
