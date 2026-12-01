# TRACE — Temporal Routing with Attested Context Extraction

**Proof-Carrying Clinical Context Routing over Deterministic EHR Temporal Graphs**

[![TRACE Launch Demo](documentation/media/poster.png)](documentation/media/trace-demo.mp4)

> **Watch the 65-second launch demo** → [`documentation/media/trace-demo.mp4`](documentation/media/trace-demo.mp4) (`1080p`, `3.12 MB`)<br>
> **[Full Technical Report (PDF)](documentation/paper/TRACE_Report.pdf)** · **[Architecture](documentation/architecture.md)** · **[Benchmarks](documentation/results.md)**

---

## What Is TRACE?

A single longitudinal Electronic Health Record (EHR) FHIR R4 bundle routinely exceeds **500,000 tokens**—and real ICU charts surpass **14 million tokens**. Existing approaches break down on clinical records in three ways:

1. **Long-context models overflow:** `81.2%` of held-out patient charts exceed a `128k` token window even after lossless compression.
2. **Flat RAG misses multi-hop clinical structure:** Top-k vector chunks sever encounter-linked conditions, procedures, decoded clinical notes, and longitudinal lab panels (`33.0%` scope recall on held-out Synthea; `18.8%` on real MIMIC-IV ICU charts).
3. **Standard retrieval cannot prove absence:** If a medication or allergy isn't in top-k chunks, flat RAG can only guess—it cannot certify that zero matching orders exist in the chart.

**TRACE** solves this by compiling any raw FHIR R4 bundle into a deterministic **temporal graph** in milliseconds (`$0` LLM cost), executing a composable **6-operator graph + hybrid search algebra**, packing token-bounded subgraphs alongside **machine-verifiable `#cert_N` completeness certificates**, and verifying every generated claim across **three independent tiers** (RFC 6901 pointers, exact `Decimal` math, and local DeBERTa-v3-large NLI entailment).

---

## How It Works

```text
Raw FHIR R4 Bundle (583k – 14.8M tokens)
  │
  ├─► Lossless Normalization (17 clinical types · Base64 note/report decoding · RFC 6901 pointers)
  ├─► Deterministic Temporal Graph (14 ms Synthea / 46 ms MIMIC-IV median · $0 · 100% pointer integrity)
  ├─► System One ML Router + 6 Composable GraphOps + Qwen3-0.6B / BM25 Hybrid Search
  ├─► Quota-Stratified Packer + First-Class #cert_N Proofs (VERIFIED_ABSENCE · COMPLETE · TRUNCATED)
  └─► 3-Tier Verification & 1-Shot Repair (Tier-1 Pointers · Tier-2 Decimal/Date · Tier-3 DeBERTa NLI)
```

### Core Capabilities

- **Zero Hardcoding / Schema-Driven Graph:** Discovers recursive FHIR R4 references, `DURING_ENCOUNTER` containment, and multi-component lab panels (e.g., Systolic/Diastolic Blood Pressure) generically—transferring zero-shot from synthetic charts to 933,728 real hospital ICU resources.
- **Proof-Carrying `#cert_N` Receipts:** Every operator emits a citable certificate (`VERIFIED_ABSENCE`, `COMPLETE`, or `TRUNCATED` with exact `scanned / matched / packed / omitted` counts), enabling verified true-negative medication and allergy checks instead of hedging.
- **3-Tier Post-Generation Verification:** Checks every claim against raw unmodified FHIR R4 JSON pointers (Tier-1), exact `Decimal` deltas, dates, and negation polarity (Tier-2), and local `DeBERTa-v3-large` semantic entailment (Tier-3), with a bounded 1-shot repair loop.
- **Interactive Clinical Workspace (`code/webapp/`):** Local web app featuring a persistent Clinical Context Bar, interactive dual-series trend charts with lossless hover tooltips, `#cert_N` Verified Absence proof strips, an auditable `Trace` panel, and an RFC 6901 raw FHIR Source Inspector.

---

## Verified Benchmarks

All results below are measured on **locked held-out evaluations** (`documentation/benchmarks/part-b-eval.json`) with zero test-set tuning and 10,000-resample paired bootstrap tests.

### Held-Out Synthea (`32` Patients · `160` Tasks/Arm) & Zero-Shot Real MIMIC-IV ICU (`100` Patients · `933,728` Resources)

| Benchmark Track | System | Direct Recall | Scope Recall | Mean Tokens | Tier-1 Pass | Symbolic `T1+2` | Endpoint Fact Acc | True-Neg Verified | Cost / Query |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Synthea Held-Out** (`n=160`) | Flat-Qwen (`8k`) | 50.6% | 33.0% | 8,087 | 98.8% | 56.9% | 3.1% | 0.0% | `$0.0015` |
| **Synthea Held-Out** (`n=160`) | Long-Context (`≤128k`)* | 16.9% | 16.9% | 67,108 | — | 8.8% | 0.0% | 0.0% | — |
| **Synthea Held-Out** (`n=160`) | **TRACE (`gpt-6-luna`)** | **93.6%** | **91.8%** | **6,959** | **97.5%** | **84.4%** | **78.1%** | 93.3% | `$0.0032` |
| **Synthea Held-Out** (`n=160`) | **TRACE (`Qwen3-30B-A3B`)** | 93.2% | 91.7% | 6,898 | 81.2% | 69.4% | 37.5% | **100.0%** | `$0.0031` |
| **Synthea Held-Out** (`n=160`) | **TRACE (`Amazon Nova Micro`)** | 92.9% | 90.8% | 6,983 | 58.1% | 55.6% | 37.5% | 80.0% | **`$0.0007`** |
| **MIMIC-IV ICU Zero-Shot** (`n=60`) | Flat-Qwen (`8k`) | 51.3% | 18.8% | 8,100 | 88.3% | 40.0% | 13.3% | 0.0% | `$0.0017` |
| **MIMIC-IV ICU Zero-Shot** (`n=60`) | **TRACE (`gpt-6-luna`, `8k`)** | **85.4%** | **84.2%** | **7,118** | **100.0%** | **71.7%** | **80.0%** | **100.0%** (`7/7`) | `$0.0038` |

*\*`81.2%` (`26/32`) of held-out Synthea bundles overflow `128k`. All recall, endpoint accuracy, and true-negative gains over Flat-Qwen are statistically significant at `p = 0.0001`. Across all 933,728 real MIMIC-IV ICU resources, TRACE preserves `100.0%` RFC 6901 pointers with a `46.25 ms` median graph build time.*

<p align="center">
  <img src="documentation/paper/Fig/m3_multimodel_pareto.png" width="49%" alt="Multi-model Pareto comparison" />
  <img src="documentation/paper/Fig/m3_mimic_zero_shot.png" width="49%" alt="Zero-shot MIMIC-IV ICU transfer" />
</p>

See [`documentation/results.md`](documentation/results.md) and [`documentation/paper/TRACE_Report.pdf`](documentation/paper/TRACE_Report.pdf) for full ablations, budget curves, and `$0` post-hoc verifier calibration analysis.

---

## Repository Structure

```text
trace/
├── code/                       # Complete runnable TRACE engine, clinical web app & tests
│   ├── data_eda/               # Lossless FHIR R4 normalization, Base64 decoding, dataset split, MIMIC-IV adapter
│   ├── retrieval/              # PatientTemporalGraph, 6-op GraphOp DSL, Qwen3/BM25 hybrid, Stratified Packer, System One router
│   ├── answer_demo/            # ContextRouterAgent, GraphOp planner, 3-Tier verifier (RFC 6901 + Decimal + DeBERTa NLI)
│   ├── webapp/                 # Interactive clinical web workspace (Python + LangGraph backend, React/Vite UI)
│   ├── tests/                  # Unit & integration test suite
│   ├── data/router/            # Pre-trained calibrated System One router weights
│   └── requirements.txt        # Core Python dependencies
└── documentation/              # Technical report, architecture, benchmarks & launch media
    ├── media/                  # Launch video (trace-demo.mp4) and hero poster (poster.png)
    ├── paper/                  # Compiled 40-page report (TRACE_Report.pdf), LaTeX source & publication figures
    ├── benchmarks/             # Locked held-out evaluation JSON, summaries & verifier audit
    ├── architecture.md         # System design and component reference
    └── results.md              # Detailed benchmark tables and methodology
```

---

## Quickstart

All commands run from inside `code/`:

```sh
cd code
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -r webapp/requirements.txt

# 1. Download open Synthea FHIR R4 cohort and verify the 80/32 split
python -m data_eda.dataset
python -m data_eda.split

# 2. Launch the interactive clinical workspace (open http://127.0.0.1:8780)
python -m webapp.server --port 8780
```

- **`$0` Preview Mode** works immediately without an API key—running full temporal graph routing, interactive trend charts, `#cert_N` Verified Absence checks, and raw FHIR R4 inspection locally.
- Set `PORTKEY_API_KEY` (or configure OpenAI / Bedrock credentials in `answer_demo/generation_gateway.py`) to enable full **Clinical Agent** synthesis and 3-tier verification.
- To rebuild or test the React frontend:
  ```sh
  cd code/webapp/frontend && npm install && npm run test && npm run build
  ```
- To run the Python test suite:
  ```sh
  cd code && pytest tests/ -v
  ```

> **Note on MIMIC-IV Data:** Raw PhysioNet MIMIC-IV-on-FHIR Demo bundles are excluded from this public repository to respect PhysioNet licensing. Use `code/data_eda/mimic_fhir.py` after downloading MIMIC-IV Clinical Database Demo on FHIR v2.1.0 directly from PhysioNet.

---

## License

Released under the [MIT License](LICENSE).
