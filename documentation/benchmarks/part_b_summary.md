# Milestone 3 — Part B: Locked Multi-Model & Real-World EHR Evaluation

- **Frozen Runtime:** `seminar6-runtime-v15` (`manifest.json` SHA-256: `9ae3061cd1f5550f40cb474c51b37a1c36a8d7850750b8508b5528831d91ba54`)
- **Total Verified API Spend:** `$2.6741 USD` (Hard cap: `$5.00 USD`)
- **Planner Shortcut Threshold:** `planner_shortcut_confidence = 0.75`
- **Tier-3 Local NLI Verifier:** `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`
- **Held-Out Synthea Cohort (32 patients / 160 tasks):** `6/32` patients fit `<=120k` compressed v2 evidence tokens; `26/32` overflow (`81.2%`). Median raw JSON: `684,260` tokens (max `3,269,259`).

## Track 1 — 32 Held-Out Synthea Evaluation Patients (160 Tasks)

### Unified Retrieval, Faithfulness, Clinical Accuracy & Efficiency (`Corrected-v2` / `Legacy-v1`)

| Arm / Backbone | Direct Rec (v2 / v1) | Scope Rec (v2 / v1) | Endpoint Fact Acc (T1+2 / Strict) | True-Neg Verif (T1+2 / Strict) | Tier-1 (Pre -> Post) | Tier-2 (Pre -> Post) | Symbolic T1+2 (Pre -> Post) | T1+2+NoContra | Tier-3 NLI (Pre -> Post) | Combined 3-Tier (Pre -> Post) | Repair Recov (T1+2 / Strict) | Mean Packed Tok | Overflow | E2E p50 / Mean (s) | Cost / Query |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Arm 1: Flat-Qwen (8k)** (`global.openai.gpt-6-luna`) | 0.5063 / 0.5063 | 0.3302 / 0.3389 | 3.1% / 0.0% | 0.0% / 0.0% | 98.8% -> 98.8% | 56.9% -> 56.9% | 56.9% -> 56.9% | 45.6% | 29.4% -> 29.4% | 23.1% -> 23.1% | 0/0 | 8,087 | 0.0% | 7.06s / 7.76s | `$0.00152` |
| **Arm 2: Long-Context <=128k** (`global.openai.gpt-6-luna`) | 0.1688 / 0.1688 | 0.1688 / 0.1688 | 0.0% / 0.0% | 0.0% / 0.0% | 17.5% -> 17.5% | 8.8% -> 8.8% | 8.8% -> 8.8% | 7.5% | 5.6% -> 5.6% | 3.1% -> 3.1% | 0/0 | 67,108 | 81.2% | 7.97s / 8.86s | `$0.00154` |
| **Arm 3: Graph-DSL (No Repair)** (`global.openai.gpt-6-luna`) | 0.9355 / 0.9355 | 0.9167 / 0.9138 | 3.1% / 3.1% | 46.7% / 6.7% | 36.2% -> 36.2% | 20.0% -> 20.0% | 20.0% -> 20.0% | 16.9% | 3.8% -> 3.8% | 2.5% -> 2.5% | 0/0 | 6,968 | 0.0% | 8.48s / 9.69s | `$0.00170` |
| **Arm 4a: Full Graph Router (gpt-6-luna)** (`global.openai.gpt-6-luna`) | 0.9358 / 0.9358 | 0.9177 / 0.9149 | 78.1% / 40.6% | 93.3% / 80.0% | 38.8% -> 97.5% | 22.5% -> 84.4% | 22.5% -> 84.4% | 66.9% | 5.6% -> 30.6% | 5.0% -> 27.5% | 101/124 / 36/152 | 6,959 | 0.0% | 16.86s / 19.19s | `$0.00319` |
| **Arm 4b: Full Graph Router (Qwen3-30B-A3B)** (`qwen.qwen3-coder-30b-a3b-v1:0`) | 0.9323 / 0.9323 | 0.9172 / 0.9144 | 37.5% / 31.2% | 100.0% / 93.3% | 61.3% -> 81.2% | 46.2% -> 69.4% | 46.2% -> 69.4% | 58.1% | 20.0% -> 34.4% | 17.5% -> 31.9% | 41/86 / 23/132 | 6,898 | 0.0% | 7.15s / 8.73s | `$0.00312` |
| **Arm 4c: Full Graph Router (Amazon Nova Micro)** (`eu.amazon.nova-micro-v1:0`) | 0.9285 / 0.9285 | 0.9076 / 0.9048 | 37.5% / 37.5% | 80.0% / 80.0% | 50.0% -> 58.1% | 43.1% -> 55.6% | 43.1% -> 55.6% | 53.8% | 28.1% -> 36.2% | 26.2% -> 36.2% | 25/91 / 16/118 | 6,983 | 0.0% | 5.60s / 5.70s | `$0.00071` |

**Arm 2 Fitting-Patient Subset (`6/32` patients, `30` tasks fitting `<=120k` tokens):** Arm 2 fitting Direct/Scope (`v2`): `0.9000` / `0.9000`, Symbolic T1+2: `46.7%`, Strict 3-Tier: `16.7%`, Endpoint Fact Acc (T1+2 / Strict): `0.0%` / `0.0%` vs. Arm 4a fitting Symbolic T1+2: `83.3%`, Strict 3-Tier: `30.0%`, Endpoint Fact Acc (T1+2 / Strict): `66.7%` / `33.3%`.

### Paired Bootstrap Significance Tests (`10,000` Resamples; Arm 4a vs. Baselines & Ablation)

| Comparison | Direct Rec v2 (diff / p) | Scope Rec v2 (diff / p) | Symbolic T1+2 (diff / p) | T1+2+NoContra (diff / p) | Strict 3-Tier (diff / p) | Endpoint Fact T1+2 (diff / p) | True-Neg T1+2 (diff / p) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Arm 4a vs Arm 1 (Flat-Qwen 8k) | +0.4295 (p=0.0001) | +0.5875 (p=0.0001) | +0.2750 (p=0.0001) | +0.2125 (p=0.0001) | +0.0437 (p=0.3966) | +0.7500 (p=0.0001) | +0.9333 (p=0.0001) |
| Arm 4a vs Arm 2 (Long-Ctx Full Cohort) | +0.7670 (p=0.0001) | +0.7489 (p=0.0001) | +0.7562 (p=0.0001) | +0.5938 (p=0.0001) | +0.2437 (p=0.0001) | +0.7812 (p=0.0001) | +0.9333 (p=0.0001) |
| Arm 4a vs Arm 2 (Long-Ctx Fitting Subset) | +0.0444 (p=0.1166) | +0.0201 (p=0.1515) | +0.3667 (p=0.0017) | +0.3000 (p=0.0073) | +0.1333 (p=0.3415) | +0.6667 (p=0.0018) | +1.0000 (p=0.0001) |
| Arm 4a vs Arm 3 (Graph-DSL No Repair) | +0.0003 (p=0.6301) | +0.0009 (p=0.5913) | +0.6438 (p=0.0001) | +0.5000 (p=0.0001) | +0.2500 (p=0.0001) | +0.7500 (p=0.0001) | +0.4667 (p=0.0052) |
| MIMIC Full Graph 8k vs MIMIC Flat-Qwen 8k | +0.3403 (p=0.0001) | +0.6541 (p=0.0001) | +0.3167 (p=0.0004) | +0.0833 (p=0.2346) | +0.1167 (p=0.0419) | +0.6667 (p=0.0001) | +1.0000 (p=0.0001) |

## Track 2 — Real-World MIMIC-IV-on-FHIR Demo Live LLM Slice (60 Stratified ICU Tasks @ 8,192 Tokens)

| Arm (`global.openai.gpt-6-luna` @ 8k) | Direct Rec | Scope Rec | Endpoint Fact (T1+2 / Strict) | True-Neg Verif (T1+2 / Strict) | Tier-1 (Pre -> Post) | Tier-2 (Pre -> Post) | Symbolic T1+2 (Pre -> Post) | T1+2+NoContra | Tier-3 NLI (Pre -> Post) | Combined 3-Tier (Pre -> Post) | Repair Recov (T1+2 / Strict) | Mean Packed Tok | E2E p50 / Mean (s) | Cost / Query |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **MIMIC Flat-Qwen (8k)** | 0.5134 | 0.1878 | 13.3% / 0.0% | 0.0% / 0.0% | 88.3% -> 88.3% | 40.0% -> 40.0% | 40.0% -> 40.0% | 35.0% | 20.0% -> 20.0% | 18.3% -> 18.3% | 0/0 | 8,100 | 8.49s / 9.13s | `$0.00174` |
| **MIMIC Full Graph Router (8k)** | 0.8537 | 0.8419 | 80.0% / 40.0% | 100.0% / 100.0% | 48.3% -> 100.0% | 25.0% -> 71.7% | 25.0% -> 71.7% | 43.3% | 5.0% -> 31.7% | 5.0% -> 30.0% | 29/45 / 15/57 | 7,118 | 25.27s / 24.09s | `$0.00378` |

## Verifier Error-Mode Decomposition & Accounting Disclosures

1. **Tier-1 `#cert_N` Schema Alignment (Why 1-Shot Repair Lifts Arm 3 -> Arm 4a by `+64.4 pp` Symbolic T1+2):** In frozen `seminar6-runtime-v15`, `pack_stratified_subgraph()` prints short receipt labels (`scanned=`, `matched=`, `packed=`, `raw_counts=`) while Tier-1 `check_answer()` enforces canonical keys (`scanned_count`, `matched_count`, `packed_count`, `raw_counts_by_type`). On Draft 1 (Arm 3), `gpt-6-luna` frequently emits short keys (36.2% Tier-1), whereas a single structured verifier error in Arm 4a recovers Tier-1 to **97.5%** (`100.0%` on MIMIC-IV) and Symbolic `T1+2` to **84.4%** (`101/124` symbolic repairs recovered).
2. **Tier-2 ISO-8601 Time-Component False Positives:** When generators emit full timestamps (`YYYY-MM-DDTHH:MM:SS+00:00`), `_DATE_RE` strips `YYYY-MM-DD`, leaving minute/second tokens (`00`, `38`, `44`) that Tier-2's integer matcher checks as clinical values. This affected both Flat-Qwen (`56.9%` T2) and Graph Router Draft 1, while 1-shot repair largely resolved it (`84.4%` T2 on Arm 4a).
3. **Tier-3 NLI Premise-Compression Neutrality vs. True Contradictions:** Although local DeBERTa-v3-large achieved `1.0000` F1 on synthetic claims using fields present in `verbalize_node()`, real held-out LLM claims frequently cite secondary FHIR fields accurately present in raw JSON (`deceasedDateTime`, `insurance.coverage.display`, `item[]`, or conservative epistemic hedges) that 1-sentence `verbalize_node()` omits. Consequently, on Arm 4a `61/160` (`38.1%`) Tier-1+2-verified outputs were flagged as `neutral` (`p_contradiction < 0.50`) rather than `contradiction`. Reporting Symbolic `T1+2` (`84.4%`), Contradiction-Free `T1+2+NoContra` (`66.9%`), and Strict 3-Tier (`27.5%`) together isolates this exact calibration boundary without altering frozen `seminar6-runtime-v15`.
4. **Preserved Aborted Attempt Accounting:** An initial Arm 4c attempt on `minimax.minimax-m2.5` (230B open-weight MoE) was aborted after `40/160` tasks (`~129s` mean latency, Bedrock upstream connection timeouts and reasoning-token `max_tokens` overflows) and replaced with `eu.amazon.nova-micro-v1:0` (`160/160`, 0 errors, `5.60s` p50, `$0.00071/query`). The aborted MiniMax checkpoint (`outputs/milestone3-part-b/checkpoints/arm4c_full_minimax_m25.jsonl`) and its exact `$0.22` API spend remain preserved in `outputs/milestone3-part-b/spend_ledger.jsonl` and included in the `$2.6741 USD` total spend.
