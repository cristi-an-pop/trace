# Post-Hoc Verifier False-Positive Audit (Offline over Frozen `seminar6-runtime-v15` Outputs)

- **Additional LLM Spend:** `$0.00 USD` (strictly offline re-scoring of saved Part B JSONL checkpoints)
- **Primary Runtime Status:** `seminar6-runtime-v15` (`manifest.json` SHA-256 `9ae3061cd1f5550f40cb474c51b37a1c36a8d7850750b8508b5528831d91ba54`) remains **100% unmodified**.
- **Dev 60-Claim Adversarial Zero-Regression Gate:** `TP=30`, `FP=0`, `TN=30`, `FN=0` (`Precision=1.0000`, `Recall=1.0000`, `F1=1.0000`, `FPR=0.0000`).

## Frozen `v15` vs. Post-Hoc Calibrated Verifier Across All 8 Arms

| Arm | Frozen `v15` T1+2 | Calibrated T1+2 (`+Fix1+2`) | Frozen `v15` Strict 3-Tier | Calibrated `T1+2+NoContra` | Calibrated Strict 3-Tier (`+Fix1+2+3`) | Calibrated Endpoint Fact (T1+2 / Strict) | Calibrated True-Neg (T1+2 / Strict) | Rescued `v15` Rejections |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Arm 1: Flat-Qwen (8k)** | 56.9% | **78.1%** (+21.2 pp) | 23.1% | 61.3% | **43.8%** (+20.6 pp) | 71.9% / 53.1% | 0.0% / 0.0% | 33/123 (26.8%) |
| **Arm 2: Long-Context <=128k** | 8.8% | **13.1%** (+4.4 pp) | 3.1% | 10.6% | **6.9%** (+3.8 pp) | 9.4% / 6.2% | 0.0% / 0.0% | 6/25 (24.0%) |
| **Arm 3: Graph-DSL (No Repair)** | 20.0% | **55.0%** (+35.0 pp) | 2.5% | 44.4% | **14.4%** (+11.9 pp) | 15.6% / 6.2% | 80.0% / 33.3% | 19/156 (12.2%) |
| **Arm 4a: Full Graph Router (gpt-6-luna)** | 84.4% | **89.4%** (+5.0 pp) | 27.5% | 75.0% | **50.6%** (+23.1 pp) | 78.1% / 53.1% | 93.3% / 93.3% | 38/116 (32.8%) |
| **Arm 4b: Full Graph Router (Qwen3-30B-A3B)** | 69.4% | **71.9%** (+2.5 pp) | 31.9% | 63.7% | **37.5%** (+5.6 pp) | 37.5% / 25.0% | 100.0% / 93.3% | 11/109 (10.1%) |
| **Arm 4c: Full Graph Router (Amazon Nova Micro)** | 55.6% | **58.1%** (+2.5 pp) | 36.2% | 56.9% | **35.6%** (-0.6 pp) | 37.5% / 37.5% | 80.0% / 80.0% | 1/102 (1.0%) |
| **MIMIC Flat-Qwen (8k)** | 40.0% | **73.3%** (+33.3 pp) | 18.3% | 55.0% | **36.7%** (+18.3 pp) | 60.0% / 13.3% | 0.0% / 0.0% | 11/49 (22.4%) |
| **MIMIC Full Graph Router (8k)** | 71.7% | **78.3%** (+6.7 pp) | 30.0% | 58.3% | **45.0%** (+15.0 pp) | 86.7% / 46.7% | 100.0% / 100.0% | 9/42 (21.4%) |

## Attribution of Frozen `v15` Non-Overflow Rejections (All 8 Arms Combined)

- **Total non-overflow strict rejections in frozen `v15`:** `722`
- **Rescued verifier false positives (all 3 fixes combined):** `128` (**`17.7%`** of all `v15` rejections):
  - **Bug 1 (`#cert_N` short-key aliases `scanned`/`matched`/`packed`/`omitted`/`raw_counts`):** `20` (`2.8%`)
  - **Bug 2 (ISO-8601 / `HH:MM:SS` clock-time integer extraction):** `37` (`5.1%`)
  - **Bug 3 (Tier-3 DeBERTa NLI premise-compression neutrality):** `71` (`9.8%`)
- **Remaining failures after calibration:** `594` (**`82.3%`** of `v15` rejections):
  - `remaining_t3_neutral_unsupported`: `213` (29.5%)
  - `true_t3_contradiction`: `107` (14.8%)
  - `true_t2_ungrounded_number`: `92` (12.7%)
  - `true_t1_invalid_pointer`: `79` (10.9%)
  - `true_t1_invalid_cert_field`: `76` (10.5%)
  - `true_t2_polarity_conflict`: `16` (2.2%)
  - `true_t2_ungrounded_date`: `11` (1.5%)
