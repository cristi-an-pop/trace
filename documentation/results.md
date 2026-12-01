# TRACE Evaluation & Benchmarks

All reported numbers come directly from locked held-out evaluations in [`benchmarks/part-b-eval.json`](benchmarks/part-b-eval.json) and the `$0` offline verifier calibration audit in [`benchmarks/verifier_false_positive_audit.json`](benchmarks/verifier_false_positive_audit.json). Neither the 32 held-out Synthea patients nor the 100 real-world MIMIC-IV ICU patients were used during router training, graph design, or prompt tuning.

## Track 1 — Held-Out Synthea Evaluation (`32` Patients, `160` Tasks/Arm)

Cohort scale: **`81.2%` (`26/32`)** of held-out bundles overflow a `128k` context window even after lossless compression (median raw bundle: `684,260` tokens; median compressed: `179,241` tokens).

| System / Arm | Direct Recall | Scope Recall | Mean Packed Tok | Tier-1 Pass | Symbolic `T1+2` | Strict 3-Tier | Endpoint Fact (`T1+2`) | True-Neg Verified (`T1+2`) | Cost / Query |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Flat-Qwen (`8k`, `gpt-6-luna`) | 0.5063 | 0.3302 | 8,087 | 98.8% | 56.9% | 23.1% | 3.1% | 0.0% | `$0.00152` |
| Long-Context (`≤128k`, `gpt-6-luna`)* | 0.1688 | 0.1688 | 67,108 | — | 8.8% | 4.4% | 0.0% | 0.0% | — |
| TRACE — No Repair (`gpt-6-luna`) | 0.9355 | 0.9167 | 6,968 | 36.2% | 20.0% | 2.5% | 3.1% | 46.7% | `$0.00178` |
| **TRACE Full (`gpt-6-luna`)** | **0.9358** | **0.9177** | **6,959** | **97.5%** | **84.4%** | 27.5% | **78.1%** | 93.3% | `$0.00319` |
| **TRACE Full (`Qwen3-30B-A3B`)** | 0.9323 | 0.9172 | 6,898 | 81.2% | 69.4% | 31.9% | 37.5% | **100.0%** | `$0.00312` |
| **TRACE Full (`Amazon Nova Micro`)** | 0.9285 | 0.9076 | 6,983 | 58.1% | 55.6% | **36.2%** | 37.5% | 80.0% | **`$0.00071`** |

*\*Long-Context overflows on `81.2%` of patients. Even restricted solely to the `6/32` fitting patients (`30` tasks), TRACE (`gpt-6-luna`) outperforms Long-Context on Symbolic `T1+2` (`83.3%` vs. `46.7%`, `p = 0.0017`), Endpoint Fact Accuracy (`66.7%` vs. `0.0%`, `p = 0.0018`), and True-Negative Verification (`100.0%` vs. `0.0%`, `p = 0.0001`).*

- **Paired bootstrap significance (`10,000` resamples):** TRACE vs. Flat-Qwen gains `+0.4295` direct / `+0.5875` scope recall (`p = 0.0001`), `+27.5 pp` Symbolic `T1+2` (`p = 0.0001`), `+75.0 pp` Endpoint Fact Accuracy (`p = 0.0001`), and `+93.3 pp` True-Negative Verification (`p = 0.0001`).
- **1-shot repair impact:** Lifts TRACE (`gpt-6-luna`) Tier-1 from `38.8% → 97.5%` and Symbolic `T1+2` by `+64.4 pp` (`20.0% → 84.4%`, `p = 0.0001`).

## Track 2 — Zero-Shot Real-World MIMIC-IV-on-FHIR ICU (`100` Patients, `933,728` Resources)

Evaluated zero-shot with **zero MIMIC-specific rules or code mappings**:
- **Graph Compilation:** `933,728 / 933,728` (**`100.0%`**) RFC 6901 pointer preservation; median build latency **`46.25 ms`** (largest patient: `52,765` resources / `14.8M` raw tokens).
- **Live 8k ICU Evaluation (`n = 60` stratified tasks, `gpt-6-luna`):**

| System (`8k` Budget) | Direct Recall | Scope Recall | Mean Packed Tok | Tier-1 Pass | Symbolic `T1+2` | Strict 3-Tier | Endpoint Fact (`T1+2`) | True-Neg Verified | Cost / Query |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Flat-Qwen (`8k`) | 0.5134 | 0.1878 | 8,100 | 88.3% | 40.0% | 18.3% | 13.3% | 0.0% | `$0.00174` |
| **TRACE Full (`8k`)** | **0.8537** | **0.8419** | **7,118** | **100.0%** | **71.7%** | **30.0%** | **80.0%** | **100.0%** (`7/7`) | `$0.00378` |
| *Paired Bootstrap `p`-value* | `0.0001` | `0.0001` | — | `0.0091` | `0.0004` | `0.0419` | `0.0001` | `0.0001` | — |

## Offline Post-Hoc Verifier Calibration Audit (`$0` LLM Spend)

Re-scoring the frozen outputs offline ([`benchmarks/verifier_false_positive_audit.md`](benchmarks/verifier_false_positive_audit.md)) verified zero regression on the 60-claim dev adversarial NLI suite (`F1 = 1.0000`, `FPR = 0.0000`) and attributed **`128 / 722` (`17.7%`)** of strict verifier rejections to three isolated verifier false-positive modes (`#cert_N` short-key aliases, ISO-8601 `HH:MM:SS` clock-time integers, and Tier-3 premise compression), lifting calibrated TRACE (`gpt-6-luna`) Symbolic `T1+2` to **`89.4%`** and Strict 3-Tier to **`50.6%`** (`45.0%` on MIMIC-IV).

## Full Artifacts

- **Technical Report (40 pages):** [`paper/TRACE_Report.pdf`](paper/TRACE_Report.pdf) (LaTeX source in [`paper/model.tex`](paper/model.tex), figures in [`paper/Fig/`](paper/Fig/))
- **Raw Benchmark JSON:** [`benchmarks/part-b-eval.json`](benchmarks/part-b-eval.json) & [`benchmarks/part_b_summary.md`](benchmarks/part_b_summary.md)
- **Verifier Error Attribution:** [`benchmarks/verifier_false_positive_audit.md`](benchmarks/verifier_false_positive_audit.md) & [`.json`](benchmarks/verifier_false_positive_audit.json)
