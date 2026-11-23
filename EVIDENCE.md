# Evidence checklist

One row per Required-Evidence bullet: producing script -> result file(s) -> figure.

| Task | Evidence | Script | Result file(s) | Figure |
|---|---|---|---|---|
| 1 | Two PPL suites + HellaSwag (acc, acc_norm, N, mean NLL), all conditions, paired change vs FP16 | `task1_compress.run`, `analysis` | `results/task1/cond_<c>.json`, `per_example/<c>_{wikitext,c4val,hellaswag}.jsonl`, `summary.csv` | `t1_pruning_quality.pdf`, `t1_quant_quality_vs_bytes.pdf` |
| 1 | Sensitivity visualisation per adaptive method, final sparsity / bit maps, matched-budget checks | `sensitivity`, `allocate` | `sensitivity.json`, `alloc_p3_{50,75}.json`, `alloc_q3_{int4,int3}budget.json` (all candidates + dev NLL) | `t1_p3_sensitivity_allocation.pdf`, `t1_q3_sensitivity_bits.pdf` |
| 1 | Calibration error vs held-out quality; does dev/calibration improvement transfer | `run`, `analysis` | `layer_errors/<c>.json`, `calib_vs_heldout.json` | - |
| 1 | Paired 95% bootstrap P3-P2, Q3-Q2 (HellaSwag examples; PPL by whole windows) | `analysis` | `bootstrap.json` | - |
| 1 | Resources: sparsity, packed bytes + metadata, sparse-16 estimate vs dense FP16, compression / calibration / selection time, peak memory, prefill 512/2048, decode 64 | `run` (`resources.py`), `calibration_meta.json` | `cond_<c>.json` (`storage`, `compression`, `resources`), `summary.csv` | - |
| 1 | Magnitude vs activation diagnostics (RQ1) | `sensitivity` | `sensitivity.json` (`mask_overlap`, `spearman_absW_wanda`, `act_norm`) | - |
| 1 | Qualitative: fixed HellaSwag selection, candidate scores across configs | `analysis` | `qualitative.jsonl` | - |
| 2 | Exact attention: output / gradient error by dtype / L, latency vs L, memory, backend table, fwd vs fwd+bwd | `bench_ops` | `results/task2/ops_bench.jsonl`, `ops_checks.json` | `t2_ops_float16.pdf`, `t2_ops_float32.pdf` |
| 2 | MQAR learning curves for every mechanism | `mqar_train` | `mqar/<run>_s<seed>/curve.jsonl` | `t2_mqar_curves_{a,b}.pdf` |
| 2 | Near / far / mixed accuracy by K, distance x load heatmap, train- vs test-mask controls | `mqar_train`, `analysis` | `mqar/*/summary.json`, `test_per_query.parquet`, `mqar_summary.csv`, `mqar_heatmaps.json` | `t2_mqar_heatmaps.pdf` |
| 2 | Theoretical vs measured MQAR resource cost | `mqar_bench` | `mqar_theoretical.json`, `mqar_bench.jsonl` | - |
| 2 | B3 intervention: prediction, state bytes, params, selection rule | config `mqar.intervention`, `mqar_train` | `mqar/delta_mixed_K16_s*/summary.json` | - |
| 2 | KV fidelity table (5 methods + FP16): accuracy, conditional accuracy, ref-answer NLL, logit KL, evidence retained, bytes; breakdowns; paired CIs | `kv_eval`, `analysis` | `kv/per_prompt.jsonl`, `kv_main_table.csv`, `kv_by_{target_tokens,position,distractors}.csv`, `kv_by_cell.csv`, `kv_bootstrap.json` | `t2_kv_accuracy_by_length.pdf` |
| 2 | Full-cache reference validation (C1) | `kv_eval`, `analysis` | `kv/validation.jsonl`, `kv_validation_summary.json` | - |
| 2 | KV systems: prefill / scoring / decode times, packed vs allocated, encode / decode + decode-step timing at B 1, 8 and both L | `kv_eval`, `kv_bench` | `kv/per_prompt.jsonl`, `kv/bench.jsonl` | - |
| 2 | Aligned generations with evidence spans, FP16 selections, masks | `kv_eval` | `kv/qualitative.jsonl` | - |
| 3 | Sampler correctness: 100k-trial Markov chi-square + rejected negative control, rollback / bonus / EOS / truncation, split prefill | `validate` | `results/task3/sampler_validation.json` | - |
| 3 | Distillation curves, parameter counts, teacher rollout / student rollout / scoring / training / merge costs, seed variation | `distill`, `merge`, `analysis` | `distill/<m>_s<seed>/{updates,presentations}.jsonl`, `summary.json`, `teacher_pool_summary.json`, `merge_check.json`, `distill_summary.csv` | `t3_distill_loss.pdf` |
| 3 | Distribution alignment on shared banks + own-student banks; by workload and position; consistency check | `banks`, `prefix_metrics`, `analysis` | `banks/*.jsonl.gz`, `prefix_metrics.parquet`, `prefix_by_{workload,position}.csv`, `prefix_paired.json`, `consistency_teacher_vs_spec.json`, `prefix_disagreements.json` | `t3_prefix_accept_by_position.pdf` |
| 3 | Speculative decoding: acceptance fractions, accepted-prefix length, target passes / token, draft work, tokens/s, latency, memory, 4-part round time, predicted vs measured speedup, break-even alpha, bootstrap CIs | `bench_spec`, `analysis` | `spec/{main,fixed64,unmerged}.jsonl`, `spec/costmodel.json`, `spec_main_table*.csv`, `spec_by_{workload,length}.csv`, `spec_bootstrap.json`, `spec_costmodel_vs_measured.json` | `t3_speedup_pred_vs_measured.pdf`, `t3_round_time_decomposition.pdf` |
| 3 | EOS / truncation, standalone student accuracy, merged vs unmerged, amortised training cost | `student_eval`, `merge`, `bench_spec --part unmerged`, `analysis` | `student_eval.jsonl`, `student_eval_table.csv`, `merge_check.json`, `spec_unmerged_table.csv`, `amortised_cost.json` | - |
