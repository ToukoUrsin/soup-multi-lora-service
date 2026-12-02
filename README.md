# Multi-LoRA training service for Qwen3-0.6B on Kaggle 2×T4

An HTTP service that trains LoRA adapters for many jobs at once on Kaggle's 2×T4. Each GPU keeps one frozen fp16 Qwen3-0.6B resident, and every active job takes its optimizer step inside a shared forward/backward pass, with each row going only through its own job's LoRA weights. **Open-seed score 1.865 in the notebook run** (in-SLA jobs per GPU-hour vs `soup train` per job, geometric mean over the four scenarios). Four harness runs of the final training code scored 1.855–1.903: two with a fast-step cap, two without, and the notebook run is one of the two without. Every run delivered all 186 jobs within SLA and passed every gate.

Entry for the Kaggle competition [Soup Backend multi-LoRA](https://www.kaggle.com/competitions/soup-backend-multi-lora). Built by Touko Ursin with AI agents (Claude).

## Measured result and how to reproduce it

Notebook run (harness kit, open seed, Kaggle GPU T4 ×2), `stand-out/score.md`:

**Score 1.865** (geometric mean of ratios 1.865; gates {'api': True, 'quality': True, 'isolation': True, 'all_four_scenarios': True}; pass threshold 1.2: PASSED; tie-break mean fast p95 1.366)

| Scenario | In SLA | Done | GPU-h | In SLA per GPU-h | Reference | Ratio | Fast slowdown p50 / p95 | Batch max wait, s | Quality pass | Mean / max Δ loss |
|---|---|---|---|---|---|---|---|---|---|---|
| steady | 40/40 | 40 | 0.139 | 288.1 | 182.1 | 1.582 | 0.61 / 0.73 | 37 | yes | -0.0026 / 0.0131 |
| burst | 56/56 | 56 | 0.166 | 337.6 | 114.9 | 2.938 | 0.66 / 1.42 | 299 | yes | 0.0002 / 0.0170 |
| hetero | 30/30 | 30 | 0.195 | 154.0 | 128.5 | 1.198 | 1.17 / 1.93 | 137 | yes | 0.0003 / 0.0457 |
| tiny | 60/60 | 60 | 0.091 | 658.1 | 302.8 | 2.173 | 0.77 / 1.38 | 22 | yes | 0.0013 / 0.0681 |

API checks: {'post_ok': True, 'post_fields': True, 'adapter_before_ready': 409, 'status_wrong_token': 404, 'adapter_wrong_token': 404, 'status_no_token': 404, 'status_unknown_job': 404, 'post_bad_tier': 400, 'post_bad_examples': 400, 'stats': 200, 'status_fields': True, 'adapter_after_done': 200, 'adapter_files_ok': True, 'pass': True}
Isolation: canary [{'neighbour': 'N0', 'with_A': 5.098912835121155, 'without_A': 5.09822416305542, 'pass': True}, {'neighbour': 'N1', 'with_A': 5.099330306053162, 'without_A': 5.098856687545776, 'pass': True}, {'neighbour': 'N2', 'with_A': 5.168319344520569, 'without_A': 5.16801905632019, 'pass': True}]; A learned {'base': 7.31375789642334, 'A': 1.0653274655342102, 'learned': True}; garbage {'P_with_Q': 0.7168581458527903, 'P_with_garbage': 0.7168817411260048, 'delta': 2.359527321449395e-05, 'pass': True}

| Version | Steady | Burst | Mixed | Tiny | Score |
|---|---|---|---|---|---|
| v1: shared steps on HF modules | 1.240 | 1.612 | 1.125 | 1.316 | 1.312 |
| + hand-written forward | 1.589 | 2.960 | 1.204 | 2.135 | 1.865 |
| + stacked multi-job LoRA, final (4 runs: 2 with the fast cap, 2 without) | 1.579–1.597 | 2.909–3.118 | 1.186–1.211 | 2.173–2.176 | 1.855–1.903 |

**Reproduce:**
1. Run https://www.kaggle.com/code/toukoursin/multi-lora-service-qwen3-solution-and-harness-run on Kaggle with GPU T4 ×2, internet on and the competition data attached. Or build the notebook from this repo with `python tools/build_notebook.py out.ipynb`.
2. The notebook writes `run.sh`, `server.py` and `worker.py` to `/kaggle/working/solution` and runs `bash run_stand.sh /kaggle/working/solution /kaggle/working/stand-out`.
3. Read the score in `stand-out/score.md`, after about 40 minutes.

The `score.md` of every harness run in the table is in `results/`. The CPU equivalence test (hand-written forward and stacked LoRA vs HF/PEFT, alone vs shared) is `tests/equiv_cpu.py SOLUTION_DIR TINY_MODEL_DIR`; build the tiny model with `tests/mk_tiny.py`.

## Architecture

- **API (server.py)**: the four endpoints on 127.0.0.1:8000.
  - A Bearer token per job: 404 for any token or job mismatch, 409 before the adapter exists, 400 for an invalid job.
  - Examples are formatted and masked with Soup's own code (`format_to_messages(row, "alpaca")` and `build_assistant_only_labels` from soup-cli 0.78.0) in a 2-process tokenizer pool.
  - The adapter is a tar with PEFT `adapter_model.safetensors` (fp16) and `adapter_config.json` (from `peft.LoraConfig`).
- **Scheduler**:
  - A fast job goes at once to the GPU with the least fast work.
  - A batch job joins a GPU while that GPU's shared step stays under 4096 tokens (prompt + answer); otherwise it waits in arrival order.
  - Each iteration, a worker builds the step from every fast job on its GPU, then batch jobs in arrival order, up to 2048 tokens when a fast job is in the step and 4096 otherwise.
  - A batch job that does not fit skips that iteration and keeps its state on the GPU.
- **Shared training step (worker.py)**: one process per GPU. Every job in the step makes one optimizer step, and all their rows go through one forward/backward of a hand-written Qwen3 forward on the frozen HF weights:
  - fused QKV and gate/up GEMMs;
  - KV heads repeated, so SDPA runs the fp16 memory-efficient kernel on T4;
  - chunked, checkpointed cross-entropy on answer positions only.
  - Per micro-batch, the LoRA A/B of its jobs are stacked (ranks zero-padded to the largest). Each layer and module applies them with one gather-bmm, in which row b uses only its own job's weights.
- **Training rules, per job**:
  - steps = ceil(n/bs)·epochs, every step made, examples shuffled per epoch with the job seed;
  - step loss = mean over all answer tokens of the step (each micro-batch weighted by 1/N of its job);
  - AdamW (0.9, 0.999, 1e-8, wd 0.01), constant lr;
  - clipping at 1.0 on the job's own norm;
  - PEFT init, dropout 0, scaling alpha/r;
  - every job trained from scratch.
- **Memory**:
  - The base model is held once per GPU in fp16.
  - Each job keeps fp32 LoRA master weights, grads and AdamW states on its GPU until it finishes.
  - Rows are length-sorted and split by a small DP into micro-batches of at most 2304 padded tokens.
  - The gather-bmm backward gathers again instead of saving per-row weight copies.
  - Peak 7.7 GB per T4 in the warm-up of the final version, which includes a full-size r64 micro-batch.
  - A step of any size (a job above the step budget runs once its GPU has no other batch work, and fast jobs always run) is split into micro-batches, so memory does not depend on the step budget.
- **Isolation inside a shared batch**:
  - A row only touches its own job's LoRA weights, so a job's gradients come only from its own rows.
  - Each job has its own loss weight, norm, clipping, optimizer and fp16 loss scale.
  - An fp16 overflow in one job redoes only that job's step, alone.
  - Tested: on CPU in fp32 the same job alone vs shared differs by at most 4.7e-6 in any parameter, and the harness isolation gate passes.
- **Network**: `run.sh` downloads the model before readiness, and the service then runs with `HF_HUB_OFFLINE=1`. Every job is handled the same way. The service is ready 67 s after `run.sh` starts.

## Hypothesis table

| # | Hypothesis | How it was tested | Result (number) | Conclusion |
|---|---|---|---|---|
| 1 | One resident fp16 base per GPU, with every job's LoRA trained in shared steps, beats `soup train` per job | Full harness run of v1 (HF modules + per-job LoRA wrappers) | Score 1.312: steady 1.240 (40/40 in SLA), burst 1.612 (47/56), mixed 1.125 (30/30), tiny 1.316 (53/60); all gates pass | Confirmed, but far from the ~2.0 ceiling. The misses are 9 burst batch jobs (throughput) and 7 tiny fast jobs (shared steps too slow) |
| 2 | Micro-batches of 6144 padded tokens fit a T4 without activation checkpointing | Warm-up on a Kaggle T4 | OOM at 13.8 GB in the cross-entropy chunk | Rejected. Micro-batches capped at 2304 padded tokens |
| 3 | The HF Qwen3 SDPA path is efficient on T4 | torch.profiler, one 8×400-token step | GQA (enable_gqa) sends SDPA to the fp32 math kernel: 224 of 1378 ms of CUDA time is attention (volta_sgemm fp32) | Rejected. Hand-written forward that repeats KV heads, so the fp16 memory-efficient kernel runs |
| 4 | Adding LoRA in place on output slices is free | torch.profiler | 2175 device-to-device copies (CopySlices) = 102 ms per step | Rejected. LoRA deltas added out of place |
| 5 | The hand-written forward equals HF/PEFT | CPU fp32, 2-layer random Qwen3: hidden states vs HF; loss with the exported adapter vs PeftModel | Hidden states match exactly (same ops in the same order); loss Δ ≤ 2e-5 (fp16 export) | Confirmed |
| 6 | The hand-written forward is faster on T4 | Timing on a Kaggle T4, same step shapes | 8×400 step 1.38 → 0.91 s; forward without grad 0.43 → 0.25 s; warm-up peak memory 11.3 → 7.9 GB | Confirmed |
| 7 | Row 6 lifts the harness score | Full harness run | Score 1.865: steady 1.589, burst 2.960, mixed 1.204, tiny 2.135; 186/186 in SLA | Confirmed |
| 8 | Stacking all jobs' LoRA weights and applying them with one gather-bmm per layer (a job holds 11 parameter tensors, one A per module group and one B per module, instead of 392 per-layer ones) keeps the training exact | CPU fp32: 3 jobs with ranks 4/8/16 and different targets trained in one shared step, PEFT loss vs ours; one job alone vs shared | Loss Δ ≤ 2e-5; alone vs shared max parameter Δ 4.7e-6 (v1 code: 1.0e-5; summation order only) | Confirmed |
| 9 | Row 8 cuts the per-job cost of shared steps on T4 | Warm-up benchmark on Kaggle T4 | 4 jobs × (1×200) shared step 0.70 s (v1) → 0.38 (row 6) → 0.27 s; 8×512 r64 step 2.02 → 1.22 s | Confirmed |
| 10 | Rows 8 and 9 lift the harness score | 4 full harness runs of the stacked-LoRA code | 1.903, 1.855, 1.893, 1.865 (mean 1.879, vs 1.865 for row 7); 186/186 in SLA in every run | Rejected at harness level. The gain is within run noise (row 12); the step-time gain (row 9) is real but the arrival schedule bounds the score. Kept as the final code because it is exact and faster |
| 11 | Capping steps that carry a fast job at 4 jobs keeps fast jobs fast | A/B with the same code, cap on vs off, 2 full harness runs each | Cap on: 1.903 / 1.855, fast p95 slowdown 1.41 / 1.37. Cap off: 1.893 / 1.865, fast p95 1.28 / 1.37 | Rejected. No difference in score (mean 1.879 both ways) and no better fast-job tail; the cap is off in the final version |
| 12 | The harness score is stable from run to run on Kaggle | Repeat runs of identical code on different Kaggle sessions | Cap on: 1.903 vs 1.855 (2.5% apart). Cap off: 1.893 vs 1.865 (1.5% apart). Burst alone ranges 2.909–3.118 | Rejected. Single-run differences under about 3% are noise. The row 7 run and the notebook run both score 1.865, from different per-scenario ratios |

## What is real, and the limits

- **Real vs synthetic**: every score comes from the organisers' harness kit (open seed) on Kaggle GPU T4 ×2, and the timings come from the same machines. The only synthetic data are the random-token warm-up jobs at startup and the CPU fp32 equivalence tests on a 2-layer random Qwen3.
- **Run noise**: about ±1.3% (row 12), and the hidden seed will move the score further.
- **Ceiling**: the open-seed ceiling is about 2.0: every job in SLA and the makespan equal to the last arrival (1.78 / 3.19 / 1.26 / 2.28). What is left is the run time of the last jobs, which run alone, and one job is not split across both GPUs.
- **Quality margin**: fp16 activations do not reproduce the baseline bit for bit. Over the 186 adapters the median loss shift is +0.0001 and the 95th percentile +0.017. The largest is +0.068, a tiny job whose 3 reference seeds all give the same loss, against the +0.10 limit.
- **Memory only**: jobs live in memory, so a restart loses them.

## Third-party code and licences

- [soup-cli](https://github.com/MakazhanAlpamys/Soup) 0.78.0, Apache-2.0: data formatting and assistant-only masks
- [PyTorch](https://github.com/pytorch/pytorch) 2.11, BSD-3-Clause
- [Transformers](https://github.com/huggingface/transformers) 5.20, Apache-2.0: weight and tokenizer loading, rotary embedding
- [PEFT](https://github.com/huggingface/peft) 0.21, Apache-2.0: `LoraConfig`
- [safetensors](https://github.com/huggingface/safetensors), Apache-2.0
- [huggingface_hub](https://github.com/huggingface/huggingface_hub), Apache-2.0
- [NumPy](https://github.com/numpy/numpy), BSD-3-Clause
- Model: [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B), Apache-2.0

Our own code is Apache-2.0. Built by Touko Ursin with AI agents (Claude).

## Licence

Apache-2.0 (see LICENSE).
