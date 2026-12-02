# Multi-LoRA training service for Qwen3-0.6B on Kaggle 2×T4

One HTTP service that trains many users' LoRA adapters at once on a single resident, frozen fp16 Qwen3-0.6B per GPU, with exact per-job training semantics. Entry for the Kaggle competition [Soup Backend multi-LoRA](https://www.kaggle.com/competitions/soup-backend-multi-lora).

Built by Touko Ursin with AI agents (Claude).

## Measured result

Official harness kit, open seed, Kaggle notebook on GPU T4 ×2 (one run per version; scores are in-SLA jobs per GPU-hour divided by the `soup train`-per-job baseline):

| Version | Steady | Burst | Mixed (hetero) | Tiny | **Score** (geo-mean) |
|---|---|---|---|---|---|
| `soup train` per job (baseline) | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| v1: shared steps on HF modules | 1.240 | 1.612 | 1.125 | 1.316 | **1.312** |
| + hand-written forward | 1.589 | 2.960 | 1.204 | 2.135 | **1.865** |
| + stacked multi-job LoRA (final) | 1.597 | 3.118 | 1.211 | 2.176 | **1.904** |

Final version: all 186 jobs delivered and in SLA, quality gate passed (largest single-adapter loss shift +0.07, limit +0.10), isolation gate passed (canary shift ≤ 0.003, A learned 7.31 → 1.07, garbage neighbour ΔP 0.00006), API checks passed, tie-break mean fast-job p95 slowdown 1.41. The open-seed ceiling (every job in SLA, finished at the last arrival) is about 2.0: 1.78 / 3.19 / 1.26 / 2.28.

Reproduce: open the Kaggle notebook (link in the writeup) or build it from this repo with `python tools/build_notebook.py out.ipynb`, run it on Kaggle with GPU T4 ×2, internet on and the competition data attached. It writes the solution to `/kaggle/working/solution` and runs `bash run_stand.sh /kaggle/working/solution /kaggle/working/stand-out`; the score is in `stand-out/score.md` (about 40 minutes).

## How it works

- **server.py**: HTTP API on 127.0.0.1:8000 (`POST /v1/jobs`, `GET /v1/jobs/{id}`, `GET /v1/jobs/{id}/adapter`, `GET /v1/stats`), Bearer-token per job (404 for any token or job mismatch, 409 before the adapter exists, 400 for invalid jobs). Examples are formatted and masked with Soup's own code (`soup_cli.data.formats.format_to_messages(row, "alpaca")` + `build_assistant_only_labels`) in a 2-process tokenizer pool. Scheduler: a fast job goes at once to the GPU with the least fast work; a batch job joins a GPU while that GPU's shared step stays under a token budget (4096 answer+prompt tokens), so both GPUs stay busy and no job waits behind an idle GPU.
- **worker.py**: one process per GPU. Keeps the base model resident and trains every active job in **shared steps**: one optimizer step for each job per iteration, and the rows of all jobs in the step go through one forward/backward of the base model. Each row uses only its own job's LoRA weights: the per-job A/B matrices are stacked once per micro-batch and applied with a gather-bmm (one kernel per layer and module for all jobs, ranks padded with zeros).
  - Hand-written Qwen3 forward on the frozen HF weights: fused QKV and gate/up GEMMs, KV heads repeated so SDPA uses the memory-efficient kernel on T4 (the GQA path fell back to fp32 math), out-of-place LoRA adds, chunked and checkpointed cross-entropy.
  - Training rules of the brief, per job: steps = ceil(n/bs)·epochs with a seeded shuffle; step loss = mean over all answer tokens of the step (micro-batches are weighted by 1/N_tokens of their job); AdamW (0.9, 0.999, eps 1e-8, wd 0.01), constant lr; gradient clipping at 1.0 on the job's own norm; PEFT init (A kaiming-uniform, B zeros), dropout 0, scaling alpha/r.
  - fp16 activations with a per-job dynamic loss scale; an overflow in one job only redoes that job's step alone, so neighbours never change a job's training.
  - Export: PEFT `adapter_model.safetensors` + `adapter_config.json` (from `peft.LoraConfig`) in a tar.
- Micro-batches are planned by a small DP over length-sorted rows (padding + per-micro-batch overhead), capped at 2304 padded tokens (peak memory 7.7 GB on a 15 GB T4).

## Hypothesis table

| # | Hypothesis | How it was tested | Result (number) | Conclusion |
|---|---|---|---|---|
| 1 | One resident fp16 base per GPU + in-process LoRA training beats per-job soup train | harness full run v1 (HF modules + LoRA wrappers), steady scenario | steady ratio 1.24 (40/40 in SLA, makespan ~319 s vs 395 s) | confirmed but far from the ~1.78 ceiling |
| 2 | Micro-batches of 6144 padded tokens fit a T4 without activation checkpointing | warmup on Kaggle T4 | OOM (13.8 GB at the CE chunk) | rejected; 2304 padded tokens per micro-batch (peak 11.3 GB on HF modules, 7.7 GB final) |
| 3 | HF Qwen3 SDPA path is efficient on T4 | torch.profiler, one 8x400 step | GQA (enable_gqa) sends SDPA to the fp32 math kernel: 224 ms of 1378 ms CUDA time in attention, volta_sgemm fp32 | rejected -> hand-written forward that repeats KV heads |
| 4 | In-place LoRA add on output slices is free | profiler | 2175 DtoD memcpy (CopySlices) = 102 ms/step | rejected -> out-of-place add |
| 5 | Hand-written forward equals HF/PEFT | CPU fp32 test on a 2-layer Qwen3: hidden states vs HF; loss with exported adapter vs PeftModel | max abs Δhidden = 0.0; loss Δ ≤ 2e-5 (fp16 export) | confirmed |
| 6 | A job trained in a shared step gets the same weights as alone (isolation) | CPU fp32, 2 steps, job alone vs with a neighbour | max abs Δparam 1.0e-5 (summation order only) | confirmed |
| 7 | Hand-written lean forward (fused qkv/gate_up, KV repeat -> cutlass mem-efficient attention, out-of-place LoRA) is faster | torch.profiler / timing on Kaggle T4 (mlora-prof v3) | step 8x400: 1.38 s -> 0.914 s; fwd no-grad 0.43 -> 0.25 s; peak 6.7 GB | confirmed |
| 8 | v1 (HF modules) passes every gate end to end | full harness run on Kaggle 2xT4 (mlora-test-a) | **Score 1.312**: steady 1.240 (40/40), burst 1.612 (47/56), hetero 1.125 (30/30), tiny 1.316 (53/60); quality max dloss 0.069; isolation pass | baseline entry; misses are burst/tiny SLA |
| 9 | Lean forward (row 7) lifts the harness score | full harness run (mlora-test-b) | **Score 1.865**: steady 1.589 (40/40), burst 2.960 (56/56), hetero 1.204 (30/30), tiny 2.135 (60/60); quality max dloss 0.070; isolation pass | confirmed; ~93% of the open-seed ceiling (~2.0) |
| 10 | Stacked multi-job LoRA (one gather-bmm per layer for all jobs, 11 param tensors per job instead of 392) keeps exactness | CPU fp32: PEFT loss vs ours with mixed ranks 4/8/16 and target sets trained in one shared step; alone vs shared | loss match to 2e-5; alone vs shared max dparam 4.7e-6 | confirmed |
| 11 | Stacked LoRA (row 10) plus a 4-job cap on steps that carry a fast job cut per-job step overhead on Kaggle | warmup bench + full harness run (mlora-test-c) | 4 jobs x (1x200) shared step 0.38 -> 0.27 s; 8x512 r64 step 1.22 s (v1 2.02 s); **Score 1.904**: steady 1.597, burst 3.118, hetero 1.211, tiny 2.176, all 186 jobs in SLA, gates pass | confirmed (both changes in one run, so their shares are not separated); features frozen here |

## What is real and what is synthetic

All numbers are from the organisers' harness kit (open seed) run on Kaggle's 2×T4 machines, or from timing/profiling runs on the same machines. The only synthetic data are the dummy jobs (random token ids) the workers train for a few steps at startup to warm up kernels and the allocator, and the CPU equivalence tests on a 2-layer random Qwen3.

## Limits

- Scores are from the open seed; the hidden seed and run-to-run variance on Kaggle (not measured, one run per version) will move them.
- The score is bounded by the arrival schedule: on the open seed the ceiling (every job in SLA, makespan = last arrival) is about 2.0. The remaining gap is the run time of the last jobs, which run alone; splitting one job across both GPUs is not done.
- fp16 base and activations: per-adapter losses match the `soup train` baseline within the quality gate (max single-adapter shift +0.07, mean ≤ +0.002), not bit for bit.
- Jobs live in memory; a restart of the service loses them.

## Third-party code and licences

- [soup-cli](https://github.com/MakazhanAlpamys/Soup) 0.78.0 (Apache-2.0): data formatting and assistant-only loss masks.
- [PyTorch](https://github.com/pytorch/pytorch) 2.11 (BSD-3-Clause).
- [Transformers](https://github.com/huggingface/transformers) 5.20 (Apache-2.0): model and tokenizer loading, rotary embedding.
- [PEFT](https://github.com/huggingface/peft) 0.21 (Apache-2.0): `LoraConfig` for adapter_config.json.
- [safetensors](https://github.com/huggingface/safetensors) (Apache-2.0), [huggingface_hub](https://github.com/huggingface/huggingface_hub) (Apache-2.0), NumPy (BSD-3-Clause).
- Model: [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) (Apache-2.0).

## Licence

Apache-2.0 (see LICENSE).
