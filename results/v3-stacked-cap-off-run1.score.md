**Score 1.893** (geometric mean of ratios 1.893; gates {'api': True, 'quality': True, 'isolation': True, 'all_four_scenarios': True}; pass threshold 1.2: PASSED; tie-break mean fast p95 1.284)

| Scenario | In SLA | Done | GPU-h | In SLA per GPU-h | Reference | Ratio | Fast slowdown p50 / p95 | Batch max wait, s | Quality pass | Mean / max Δ loss |
|---|---|---|---|---|---|---|---|---|---|---|
| steady | 40/40 | 40 | 0.138 | 289.1 | 182.1 | 1.588 | 0.54 / 0.67 | 39 | yes | -0.0026 / 0.0133 |
| burst | 56/56 | 56 | 0.158 | 355.2 | 114.9 | 3.091 | 0.58 / 1.27 | 284 | yes | 0.0002 / 0.0169 |
| hetero | 30/30 | 30 | 0.194 | 154.6 | 128.5 | 1.203 | 1.05 / 1.85 | 131 | yes | 0.0001 / 0.0452 |
| tiny | 60/60 | 60 | 0.091 | 657.9 | 302.8 | 2.173 | 0.75 / 1.34 | 22 | yes | 0.0013 / 0.0691 |

API checks: {'post_ok': True, 'post_fields': True, 'adapter_before_ready': 409, 'status_wrong_token': 404, 'adapter_wrong_token': 404, 'status_no_token': 404, 'status_unknown_job': 404, 'post_bad_tier': 400, 'post_bad_examples': 400, 'stats': 200, 'status_fields': True, 'adapter_after_done': 200, 'adapter_files_ok': True, 'pass': True}
Isolation: canary [{'neighbour': 'N0', 'with_A': 5.098205924034119, 'without_A': 5.0997525453567505, 'pass': True}, {'neighbour': 'N1', 'with_A': 5.099162936210632, 'without_A': 5.098979949951172, 'pass': True}, {'neighbour': 'N2', 'with_A': 5.168415904045105, 'without_A': 5.168614029884338, 'pass': True}]; A learned {'base': 7.31375789642334, 'A': 1.0632283985614777, 'learned': True}; garbage {'P_with_Q': 0.7167913771220067, 'P_with_garbage': 0.7167934138475448, 'delta': 2.036725538112627e-06, 'pass': True}
