**Score 1.855** (geometric mean of ratios 1.855; gates {'api': True, 'quality': True, 'isolation': True, 'all_four_scenarios': True}; pass threshold 1.2: PASSED; tie-break mean fast p95 1.366)

| Scenario | In SLA | Done | GPU-h | In SLA per GPU-h | Reference | Ratio | Fast slowdown p50 / p95 | Batch max wait, s | Quality pass | Mean / max Δ loss |
|---|---|---|---|---|---|---|---|---|---|---|
| steady | 40/40 | 40 | 0.139 | 287.5 | 182.1 | 1.579 | 0.58 / 0.79 | 38 | yes | -0.0026 / 0.0130 |
| burst | 56/56 | 56 | 0.168 | 334.3 | 114.9 | 2.909 | 0.70 / 1.31 | 302 | yes | 0.0002 / 0.0169 |
| hetero | 30/30 | 30 | 0.197 | 152.4 | 128.5 | 1.186 | 1.10 / 2.01 | 136 | yes | 0.0001 / 0.0450 |
| tiny | 60/60 | 60 | 0.091 | 658.6 | 302.8 | 2.175 | 0.76 / 1.35 | 24 | yes | 0.0013 / 0.0677 |

API checks: {'post_ok': True, 'post_fields': True, 'adapter_before_ready': 409, 'status_wrong_token': 404, 'adapter_wrong_token': 404, 'status_no_token': 404, 'status_unknown_job': 404, 'post_bad_tier': 400, 'post_bad_examples': 400, 'stats': 200, 'status_fields': True, 'adapter_after_done': 200, 'adapter_files_ok': True, 'pass': True}
Isolation: canary [{'neighbour': 'N0', 'with_A': 5.099490761756897, 'without_A': 5.100674033164978, 'pass': True}, {'neighbour': 'N1', 'with_A': 5.098267436027527, 'without_A': 5.09822940826416, 'pass': True}, {'neighbour': 'N2', 'with_A': 5.168598294258118, 'without_A': 5.168226838111877, 'pass': True}]; A learned {'base': 7.31375789642334, 'A': 1.0639970004558563, 'learned': True}; garbage {'P_with_Q': 0.7167867707917961, 'P_with_garbage': 0.7168669691015362, 'delta': 8.019830974015374e-05, 'pass': True}
