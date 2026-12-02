**Score 1.904** (geometric mean of ratios 1.904; gates {'api': True, 'quality': True, 'isolation': True, 'all_four_scenarios': True}; pass threshold 1.2: PASSED; tie-break mean fast p95 1.412)

| Scenario | In SLA | Done | GPU-h | In SLA per GPU-h | Reference | Ratio | Fast slowdown p50 / p95 | Batch max wait, s | Quality pass | Mean / max Δ loss |
|---|---|---|---|---|---|---|---|---|---|---|
| steady | 40/40 | 40 | 0.138 | 290.9 | 182.1 | 1.597 | 0.56 / 0.71 | 38 | yes | -0.0026 / 0.0135 |
| burst | 56/56 | 56 | 0.156 | 358.3 | 114.9 | 3.118 | 0.59 / 1.37 | 281 | yes | 0.0002 / 0.0169 |
| hetero | 30/30 | 30 | 0.193 | 155.6 | 128.5 | 1.211 | 1.11 / 2.40 | 126 | yes | 0.0000 / 0.0454 |
| tiny | 60/60 | 60 | 0.091 | 659.0 | 302.8 | 2.176 | 0.80 / 1.17 | 22 | yes | 0.0013 / 0.0715 |

API checks: {'post_ok': True, 'post_fields': True, 'adapter_before_ready': 409, 'status_wrong_token': 404, 'adapter_wrong_token': 404, 'status_no_token': 404, 'status_unknown_job': 404, 'post_bad_tier': 400, 'post_bad_examples': 400, 'stats': 200, 'status_fields': True, 'adapter_after_done': 200, 'adapter_files_ok': True, 'pass': True}
Isolation: canary [{'neighbour': 'N0', 'with_A': 5.098517537117004, 'without_A': 5.09963846206665, 'pass': True}, {'neighbour': 'N1', 'with_A': 5.096346616744995, 'without_A': 5.0994075536727905, 'pass': True}, {'neighbour': 'N2', 'with_A': 5.167734384536743, 'without_A': 5.16867983341217, 'pass': True}]; A learned {'base': 7.31375789642334, 'A': 1.0653968453407288, 'learned': True}; garbage {'P_with_Q': 0.7167700568327894, 'P_with_garbage': 0.716710189911565, 'delta': 5.9866921224394076e-05, 'pass': True}
