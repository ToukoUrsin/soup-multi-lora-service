**Score 1.865** (geometric mean of ratios 1.865; gates {'api': True, 'quality': True, 'isolation': True, 'all_four_scenarios': True}; pass threshold 1.2: PASSED; tie-break mean fast p95 1.366)

| Scenario | In SLA | Done | GPU-h | In SLA per GPU-h | Reference | Ratio | Fast slowdown p50 / p95 | Batch max wait, s | Quality pass | Mean / max Δ loss |
|---|---|---|---|---|---|---|---|---|---|---|
| steady | 40/40 | 40 | 0.139 | 288.1 | 182.1 | 1.582 | 0.61 / 0.73 | 37 | yes | -0.0026 / 0.0131 |
| burst | 56/56 | 56 | 0.166 | 337.6 | 114.9 | 2.938 | 0.66 / 1.42 | 299 | yes | 0.0002 / 0.0170 |
| hetero | 30/30 | 30 | 0.195 | 154.0 | 128.5 | 1.198 | 1.17 / 1.93 | 137 | yes | 0.0003 / 0.0457 |
| tiny | 60/60 | 60 | 0.091 | 658.1 | 302.8 | 2.173 | 0.77 / 1.38 | 22 | yes | 0.0013 / 0.0681 |

API checks: {'post_ok': True, 'post_fields': True, 'adapter_before_ready': 409, 'status_wrong_token': 404, 'adapter_wrong_token': 404, 'status_no_token': 404, 'status_unknown_job': 404, 'post_bad_tier': 400, 'post_bad_examples': 400, 'stats': 200, 'status_fields': True, 'adapter_after_done': 200, 'adapter_files_ok': True, 'pass': True}
Isolation: canary [{'neighbour': 'N0', 'with_A': 5.098912835121155, 'without_A': 5.09822416305542, 'pass': True}, {'neighbour': 'N1', 'with_A': 5.099330306053162, 'without_A': 5.098856687545776, 'pass': True}, {'neighbour': 'N2', 'with_A': 5.168319344520569, 'without_A': 5.16801905632019, 'pass': True}]; A learned {'base': 7.31375789642334, 'A': 1.0653274655342102, 'learned': True}; garbage {'P_with_Q': 0.7168581458527903, 'P_with_garbage': 0.7168817411260048, 'delta': 2.359527321449395e-05, 'pass': True}
