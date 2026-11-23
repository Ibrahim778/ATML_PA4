# ATML PA4: Compression, Efficient Attention / KV Memory, Speculative Decoding

Code for EE-5102/CS-6304 Programming Assignment 4 (Fall 2026). Three tasks:

1. **Model compression** (`task1_compress/`): Qwen2.5-1.5B (base). Magnitude / Wanda / nonuniform
   Wanda (P1-P3) and 2:4 pruning; group-wise asymmetric RTN, AWQ-style and mixed-precision weight
   quantization (Q1-Q3); perplexity (WikiText-2, C4-val), zero-shot HellaSwag, packed-storage and
   latency/memory accounting.
2. **Attention and context memory** (`task2_attention/`): dense / tiled online-softmax / SDPA causal
   attention (A1-A3); MQAR with dense, sliding-window, dilated, linear and delta-rule attention (B1-B3);
   KV-cache eviction, quantization and hybrid retention for Qwen2.5-1.5B-Instruct at a matched INT4
   byte budget (C1-C5).
3. **Draft distillation for speculative decoding** (`task3_specdec/`): exact speculative sampling with
   cache rollback, off- vs on-policy forward-KL LoRA distillation of Qwen2.5-0.5B-Instruct against
   Qwen2.5-1.5B-Instruct, prefix-bank distribution metrics, and system-level speed benchmarks.

Global seed **6304**. All settings live in `configs/*.yaml`; every script takes `--config` plus a
selector. `scripts/pipeline.py` lists the ordered steps of each task (the `run_task*.sh` scripts and
`modal_app.py` call it). `EVIDENCE.md` maps every Required-Evidence bullet to its script and result file.

## Layout

```
configs/          base.yaml + task1_compress.yaml, task2_attention.yaml, task3_specdec.yaml
common/           io (config merge, JSONL), runtime (device, seeds, synced timing, peak memory, env record,
                  pinned-revision model loading), stats (paired bootstrap)
scripts/          fetch_data (course data repo + locked selections), record_env, pipeline, make_figures
task1_compress/   evaluate, calib, compress, apply, sensitivity, allocate, resources, run, analysis
task2_attention/  ops, bench_ops, mqar_model, mqar_train, mqar_bench, kv_cache, kv_eval, kv_bench, analysis
task3_specdec/    data, sampler, validate, distill, merge, banks, prefix_metrics, bench_spec, student_eval, analysis
tests/            unit tests on tiny random models (no downloads)
ids/              committed selections (HF revision lock copied here by fetch_data)
results/task{1,2,3}  committed machine-readable results (JSON / JSONL / CSV / parquet)
report/figures/   figures generated from results/
data/, outputs/   course data clone, caches, checkpoints, merged models (git-ignored)
```

## Environment

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu128   # Blackwell (RTX PRO 6000) needs cu128
pip install -r requirements.txt
```
`transformers==4.57.1` and `huggingface_hub==0.36.2` are pinned as the assignment requires (the cache
code uses the 4.57 `DynamicCache.layers[i].keys/.values` API). The other packages are not pinned; the
exact versions, GPU, CUDA and git commit of the reported runs are written by
`python -m scripts.record_env --tag <name>` to `results/env_<name>.json` (the Modal task 0 does this).

## Data

The course data repository `atml-pa4-datasets` (github.com/AbDu11aHHH/atml-pa4-datasets, pinned commit in
`configs/base.yaml`) is cloned into `data/atml-pa4-datasets` and its own setup script materialises the
locked files:
```bash
python -m scripts.fetch_data --public          # C4 calib/dev, WikiText-2 / C4-val windows, HellaSwag, GSM8K
python -m scripts.fetch_data --prefix-banks    # teacher + original-draft prefix banks (CUDA)
python -m scripts.fetch_data --check           # course validate_assets.py + check_setup.py
```
The setup script resolves every Hugging Face repo (datasets AND the three Qwen checkpoints) to a commit
SHA on first run; `fetch_data` copies that lock to `ids/local_source_revisions.json`, and all model and
tokenizer loads in this repo use those revisions. Commit `ids/local_source_revisions.json` and report it.
MQAR train/dev/test, KV retrieval prompts and short-form prompts are bundled in the course repo; the
MQAR training stream is generated with its `mqar_generator.make_example` (invariants checked on every example).

## Running on Modal (how the reported runs are made)

```bash
pip install modal && modal setup
modal run modal_app.py --smoke-test               # pytest on the GPU image (tiny models, minutes)
modal run --detach modal_app.py --task 0          # data + prefix banks
modal run --detach modal_app.py --task 1          # then 2, then 3 (one task at a time)
modal run modal_app.py --task 3 --only validate   # single step(s), comma-separated
modal volume get atml-pa4 results results         # fetch results (and: ids ids)
```
`modal_app.py` builds a Python 3.12 image with the cu128 PyTorch wheel, mounts the v2 Volume `atml-pa4`
for `data/ outputs/ results/ ids/` and the HF cache, and runs the task's steps in one RTX PRO 6000
container. Finished steps are skipped, so a preempted call resumes; KV evaluation and the speculative
benchmarks also resume per prompt. Without Modal, `python -m scripts.pipeline --task N` (or
`./run_taskN.sh`) runs the same steps locally on a CUDA machine; `--list` shows step status.

## Commands per task

### Task 1
```bash
python -m task1_compress.sensitivity --config configs/task1_compress.yaml   # calib stats + probes (calibration only)
python -m task1_compress.allocate    --config configs/task1_compress.yaml   # P3 / Q3 chosen on the 32-seq C4 dev split
python -m task1_compress.run         --config configs/task1_compress.yaml --all   # every condition
python -m task1_compress.analysis    --config configs/task1_compress.yaml
```
Conditions: `fp16, mag_{25,50,75}, wanda_{25,50,75}, wanda24_50, p3_{50,75}, q1_int{8,4,3}, q2_int{8,4,3},
q3_int4budget, q3_int3budget`. Full 2,000-ID HellaSwag for FP16, the three 50% pruning methods and all
INT4/INT3 Q1/Q2/Q3; the first 512 IDs otherwise (always also reported for every condition).

### Task 2
```bash
python -m task2_attention.bench_ops  --config configs/task2_attention.yaml   # A1-A3
python -m task2_attention.mqar_bench --config configs/task2_attention.yaml   # forward-only sweep + theoretical costs
python -m task2_attention.mqar_train --config configs/task2_attention.yaml --all   # 14 runs x 3 seeds + test-time controls
python -m task2_attention.kv_eval    --config configs/task2_attention.yaml   # C1-C5 quality (resumable per prompt)
python -m task2_attention.kv_bench   --config configs/task2_attention.yaml   # C5 packed encode/decode timing
python -m task2_attention.analysis   --config configs/task2_attention.yaml
```

### Task 3
```bash
python -m task3_specdec.validate     --config configs/task3_specdec.yaml        # chi-square toy + real-model checks
python -m task3_specdec.distill      --config configs/task3_specdec.yaml --prepare-pool
python -m task3_specdec.distill      --config configs/task3_specdec.yaml --method offpolicy onpolicy
python -m task3_specdec.merge        --config configs/task3_specdec.yaml
python -m task3_specdec.banks        --config configs/task3_specdec.yaml --spec --students
python -m task3_specdec.prefix_metrics --config configs/task3_specdec.yaml
python -m task3_specdec.bench_spec   --config configs/task3_specdec.yaml --part costmodel   # then main, fixed64, unmerged
python -m task3_specdec.student_eval --config configs/task3_specdec.yaml
python -m task3_specdec.analysis     --config configs/task3_specdec.yaml
```

### Figures and tests
```bash
python -m scripts.make_figures --task all     # report/figures/*.pdf from results/
python -m pytest -q tests                     # tiny random Qwen2 models; no downloads
```

## Design choices and deviations

**Shared.** FP16 weights, SDPA attention backend, batch 1 unless stated. Latencies: warm-up, then
CUDA-synchronised repetitions (`common.runtime.bench`), reported in ms with the repetition count. Peak
memory is `torch.cuda.max_memory_allocated/reserved` after a reset. Packed / serialized bytes are always
computed separately from GPU allocation.

**Task 1**
- Eligible weights: q/k/v/o/gate/up/down of all 28 blocks; embeddings (tied with the LM head, counted
  once), norms and biases stay FP16 and are added to every total.
- Calibration statistics (Wanda column norms, AWQ mean |x|, a fixed 2,048-token input subsample for
  layer-output error and the AWQ search) come from one pass of the unchanged FP16 model over the 128
  calibration sequences. This is one-shot: the Wanda and AWQ reference implementations propagate
  calibration inputs through already-compressed preceding layers; we do not.
- Pruning is per output row; zero counts are exact integers. P3 allocates per block (all 7 projections
  of a block share s_l). Candidate sensitivities: OWL outlier ratio (Wanda score > M x projection
  mean, pooled per block) and isolated-block pruning loss (calibration NLL increase when only that block
  is Wanda-pruned at 75%). Rule: linear min-max map to [s - lam, s + lam] (most sensitive block pruned
  least), mean-preserving clipped shift into [0.10, 0.85], exact integer rounding to the P1/P2 zero
  count. The candidate grid is fixed in the config; the winner is the lowest dev-split NLL.
- Quantizer (Q1/Q2/Q3 identical): 128-column groups, FP16 scale, uint8 integer zero-point per group,
  round-half-to-even, LSB-first bit packing; packed bytes = ceil(n b / 8) + 3 bytes per group (verified
  against actual serialisation of one matrix per condition). Weights are reconstructed to FP16
  (fake quantization) for evaluation: no low-bit kernels, so latency/VRAM are dense-FP16 numbers.
- AWQ-style (Q2): per-channel scales s = mean|x|^alpha (normalised), alpha from an 11-point grid chosen per
  (block, group) by calibration output error of the group's projections; inverse scales folded into
  input_layernorm (q/k/v), v_proj rows -> o_proj (scales tied across the 6 query heads sharing each KV
  head, so the fold is exact under GQA), post_attention_layernorm (gate/up) and up_proj rows -> down_proj.
  Everything folds, so Q2 has the same packed bytes as Q1. The rescaled FP16 model is checked against the
  original before rounding. Reproduced: activation-aware scale search and exact folding. Not reproduced:
  AWQ's weight-clipping search, block-output (rather than linear-output) objective, sequential input
  propagation, and its fused INT4 inference kernels.
- Q3: unit = (block, AWQ group) -> 112 units; bits in {2,3,4,8}; sensitivity = calibration output error of
  the Q2 quantizer at each bit width; greedy marginal error-per-byte upgrades from all-2-bit under the
  uniform-Q2 INT4 / INT3 packed-byte budgets; three error weightings selected on the dev split.
- HellaSwag: lm-eval-harness formatting/acc_norm convention reimplemented in `task1_compress/evaluate.py`
  (character-length normalisation).

**Task 2**
- A: the tiled kernel is a pure-PyTorch online-softmax reference; its backward is autograd through the
  Python loop (stores all tiles), it is not FlashAttention. SDPA backends are forced one at a time and
  the default dispatch is identified from profiler op names; unsupported/OOM are recorded, not hidden.
- B: output head over the 64 value IDs (label-space chance 1/64); window/dilated use dense boolean masks
  in SDPA and linear attention uses an explicit cumulative-sum prefix tensor (reported as such).
  Training streams differ per seed and are identical across methods within a seed. B3 intervention:
  delta-rule state update (selective erase-then-write), same 32x32 per-head state as the linear
  comparator (4,096 vs 4,224 FP32 bytes per head: no normaliser needed), +516 parameters per layer.
  Test-time-only controls: window mask and top-k (k=64) on the trained dense models.
- C: context = tokens before `QUESTION_BEGIN`; the identical question suffix and generated tokens are a
  shared decode-time component reported separately. Budget = actual serialized bytes of the INT4
  channel-K/token-V context cache (= M_4(L), asserted). Retention selections are per layer and shared by
  the 2 KV heads and by K/V; question-aware score = FP32 attention mass from all question-suffix queries
  (q_proj outputs captured by hooks during the normal SDPA pass, RoPE re-applied, validated against
  SDPA's own attention output) -- a simplified fixed SnapKV-style policy, not the published head-wise
  algorithm. Selected-position sets cost a ceil(L/8)-byte bitmask per layer; sink+recent costs two int32
  per layer. INT4 layouts quantize newly completed 64-token tail blocks (question + generated tokens);
  eviction and hybrid keep new tokens FP16. Quantized blocks are dequantized to FP16 for SDPA, so GPU
  allocation is NOT reduced; `kv_bench` measures packed bytes, packing/unpacking time and the
  unpack-plus-decode-step latency separately. Dev prompts: no retention parameter was tuned (8 sink, 64
  recent, budget rule all fixed by the assignment).

**Task 3**
- Prompt format: one user turn rendered by the tokenizer chat template (Qwen2.5 default system turn),
  identical to the course prefix-bank script; EOS = `<|im_end|>` / `<|endoftext|>`.
- Sampling everywhere (pool, on-policy rollouts, banks, benchmarks, standalone eval) uses our seeded
  sampler (`SpecSampler`, target-only path for ancestral sampling): `generate()` in transformers 4.57.1
  has no per-call `generator` argument, so it is not reproducible per rollout. (The course bank script
  passes `generator=` to `generate()`; 4.57.1's generation code has no such parameter, so those banks
  are probably seeded only through the global RNG state. They are used as supplied; check this on the
  first run.)
- Distillation: exactly 256 teacher-scored tokens per update (presentations split at boundaries, final
  update 64 tokens), constant LR 3e-4 (no schedule specified), FP32 adapters, FP16 autocast + GradScaler
  with overflow detection; final adapters only (no checkpoint selection). The off-policy teacher pool
  (1 sample per math prompt, 4 per short prompt) is generated once and shared by both seeds; its
  generation time is charged to each off-policy run in the amortised-cost analysis. No mid-run resume:
  a crashed distillation run restarts from scratch.
- Speculative sampler: batch 1 (no padding; a left-padding logit check is in `validate`). Per-round
  synchronised timers add a small overhead to both speculative and target-only runs alike.
- Answer extraction (math): `\boxed{}` > "answer is" > last number; short form: exact-format match.

## Attribution

- Course data repository `atml-pa4-datasets` (data, MQAR generator, setup script): used as-is from its
  clone; nothing copied into this repository.
- HellaSwag formatting follows EleutherAI lm-evaluation-harness (`hellaswag` task, MIT licence),
  reimplemented. Method references: Wanda (Sun et al.), AWQ (Lin et al.), OWL (Yin et al.), HAWQ-V2
  (Dong et al.), FlashAttention (Dao et al.), DeltaNet / delta rule (Schlag et al.; Yang et al.), SnapKV,
  KIVI, speculative sampling (Leviathan et al.), DistillSpec, GKD. No external code is copied verbatim.
- PEFT (LoRA wrapping / merging), Hugging Face transformers and PyTorch SDPA are used as libraries.
- Code written with the assistance of an LLM coding assistant; the author is responsible for every line.
