**Score 1.865** (geometric mean of ratios 1.865; gates {'api': True, 'quality': True, 'isolation': True, 'all_four_scenarios': True}; pass threshold 1.2: PASSED; tie-break mean fast p95 1.427)

| Scenario | In SLA | Done | GPU-h | In SLA per GPU-h | Reference | Ratio | Fast slowdown p50 / p95 | Batch max wait, s | Quality pass | Mean / max Δ loss |
|---|---|---|---|---|---|---|---|---|---|---|
| steady | 40/40 | 40 | 0.138 | 289.3 | 182.1 | 1.589 | 0.56 / 0.71 | 31 | yes | -0.0026 / 0.0132 |
| burst | 56/56 | 56 | 0.165 | 340.1 | 114.9 | 2.960 | 0.62 / 1.38 | 296 | yes | 0.0002 / 0.0169 |
| hetero | 30/30 | 30 | 0.194 | 154.7 | 128.5 | 1.204 | 1.05 / 1.82 | 130 | yes | 0.0004 / 0.0455 |
| tiny | 60/60 | 60 | 0.093 | 646.5 | 302.8 | 2.135 | 0.86 / 1.80 | 31 | yes | 0.0013 / 0.0698 |

API checks: {'post_ok': True, 'post_fields': True, 'adapter_before_ready': 409, 'status_wrong_token': 404, 'adapter_wrong_token': 404, 'status_no_token': 404, 'status_unknown_job': 404, 'post_bad_tier': 400, 'post_bad_examples': 400, 'stats': 200, 'status_fields': True, 'adapter_after_done': 200, 'adapter_files_ok': True, 'pass': True}
Isolation: canary [{'neighbour': 'N0', 'with_A': 5.100084185600281, 'without_A': 5.099698901176453, 'pass': True}, {'neighbour': 'N1', 'with_A': 5.0989766120910645, 'without_A': 5.099352121353149, 'pass': True}, {'neighbour': 'N2', 'with_A': 5.168143153190613, 'without_A': 5.1684250831604, 'pass': True}]; A learned {'base': 7.31375789642334, 'A': 1.064931333065033, 'learned': True}; garbage {'P_with_Q': 0.7168068767314473, 'P_with_garbage': 0.7170325561687401, 'delta': 0.00022567943729279172, 'pass': True}
