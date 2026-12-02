**Score 1.312** (geometric mean of ratios 1.312; gates {'api': True, 'quality': True, 'isolation': True, 'all_four_scenarios': True}; pass threshold 1.2: PASSED; tie-break mean fast p95 3.492)

| Scenario | In SLA | Done | GPU-h | In SLA per GPU-h | Reference | Ratio | Fast slowdown p50 / p95 | Batch max wait, s | Quality pass | Mean / max Δ loss |
|---|---|---|---|---|---|---|---|---|---|---|
| steady | 40/40 | 40 | 0.177 | 225.9 | 182.1 | 1.240 | 0.98 / 2.09 | 111 | yes | -0.0026 / 0.0135 |
| burst | 47/56 | 56 | 0.254 | 185.2 | 114.9 | 1.612 | 1.72 / 2.27 | 457 | yes | 0.0002 / 0.0170 |
| hetero | 30/30 | 30 | 0.208 | 144.5 | 128.5 | 1.125 | 1.89 / 2.46 | 220 | yes | 0.0004 / 0.0454 |
| tiny | 53/60 | 60 | 0.133 | 398.5 | 302.8 | 1.316 | 5.62 / 7.15 | 126 | yes | 0.0013 / 0.0686 |

API checks: {'post_ok': True, 'post_fields': True, 'adapter_before_ready': 409, 'status_wrong_token': 404, 'adapter_wrong_token': 404, 'status_no_token': 404, 'status_unknown_job': 404, 'post_bad_tier': 400, 'post_bad_examples': 400, 'stats': 200, 'status_fields': True, 'adapter_after_done': 200, 'adapter_files_ok': True, 'pass': True}
Isolation: canary [{'neighbour': 'N0', 'with_A': 5.1014662981033325, 'without_A': 5.1014662981033325, 'pass': True}, {'neighbour': 'N1', 'with_A': 5.099654793739319, 'without_A': 5.099221348762512, 'pass': True}, {'neighbour': 'N2', 'with_A': 5.1682658195495605, 'without_A': 5.168328046798706, 'pass': True}]; A learned {'base': 7.31375789642334, 'A': 1.065550684928894, 'learned': True}; garbage {'P_with_Q': 0.7168096333562006, 'P_with_garbage': 0.7169215482221184, 'delta': 0.00011191486591777267, 'pass': True}
