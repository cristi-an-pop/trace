# TRACE Architecture

**TRACE** (*Temporal Routing with Attested Context Extraction*) replaces brittle flat chunk retrieval with a deterministic FHIR R4 temporal graph, a composable typed query algebra, quota-stratified subgraph packing with formal completeness certificates (`#cert_N`), and three-tier post-generation verification.

```text
Unmodified FHIR R4 Bundle (Synthea or real-world MIMIC-IV-on-FHIR)
  │
  ├─► 1. Immutable Snapshot & Lossless Normalization (code/data_eda/)
  │      • SHA-256 content verification + canonical RFC 6901 JSON pointers (/entry/N/...)
  │      • 17-type clinical projection (billing/admin types isolated for on-demand raw inspection)
  │      • Lossless Base64 text/* decoding for DocumentReference & DiagnosticReport attachments
  │      • URI prefix hoisting (@prefixes / @patient)
  │
  ├─► 2. Deterministic Temporal Graph (code/retrieval/fhir_graph.py)
  │      • Schema-driven compilation (~14 ms Synthea / ~46 ms MIMIC-IV median, $0 LLM cost)
  │      • Recursive reference edges + O(N log E) DURING_ENCOUNTER containment (±24h)
  │      • NEXT_READING numeric & component[] longitudinal series + collision detection
  │      • Deterministic 1-sentence clinical verbalization (verbalize_node)
  │
  ├─► 3. Hybrid Query Routing & 6-Operator Algebra (code/retrieval/graph_dsl.py, router.py)
  │      • Sub-millisecond System One ML router (planner shortcut when confidence ≥ 0.75)
  │      • Structured LLM GraphOp planner fallback for complex multi-intent queries
  │      • 6 composable primitives: ACTIVE_SNAPSHOT, TEMPORAL_SERIES, NEIGHBORHOOD,
  │        CONCEPT_FILTER, HYBRID_SEARCH (Qwen3-Embedding-0.6B + BM25), UNINDEXED_SCAN
  │
  ├─► 4. Quota-Stratified Packing & #cert_N Proofs (code/retrieval/stratified_packer.py)
  │      • Adaptive 4k–16k token budget with proportional per-operator sub-quotas & water-filling
  │      • Capped clinical safety banner (allergies & patient demographics)
  │      • First-class citable completeness certificates: VERIFIED_ABSENCE, COMPLETE, TRUNCATED
  │
  └─► 5. Multi-Backbone Generation & 3-Tier Verification (code/answer_demo/)
         • Tier-1: Strict RFC 6901 pointer + #cert_N certificate claim resolution
         • Tier-2: Scoped Decimal arithmetic, ratios, ISO-8601 dates, and ±6-token polarity checks
         • Tier-3: Local DeBERTa-v3-large NLI entailment over verbalized evidence premises
         • Bounded 1-shot targeted repair loop when any verification tier flags an issue
```

## Module Breakdown

### `code/data_eda/` — Ingestion & Lossless Normalization
- **`evidence.py`**: Immutable FHIR bundle snapshots, SHA-256 hashing, recursive reference resolution, and RFC 6901 JSON pointer verification.
- **`normalize.py`**: 17-type clinical projection isolating administrative/billing resources (`Claim`, `ExplanationOfBenefit`, `Provenance`) for on-demand raw inspection; lossless `text/*` Base64 decoding (`<= 512 KiB`) for `DocumentReference.content[].attachment.data` and `DiagnosticReport.presentedForm[].data` verified against original raw pointers.
- **`mimic_fhir.py`**: Zero-shot HL7 FHIR R4 NDJSON-to-Bundle adapter for the PhysioNet MIMIC-IV Clinical Database Demo on FHIR v2.1.0 (100 ICU/ED patients, 933,728 resources).
- **`dataset.py`, `split.py`, `splits.py`, `eda.py`**: Cohort acquisition, exploratory token/resource analysis, and strict zero-leakage `80 / 32` development/evaluation splitting.

### `code/retrieval/` — Temporal Graph, Query DSL & Stratified Packer
- **`fhir_graph.py`**: Generic, schema-driven `PatientTemporalGraph` with zero hardcoded vendor code lists. Excludes `Patient` super-hubs from multi-hop noise, links clinical events to encounters via schema-safe temporal containment, groups longitudinal labs and multi-component panels (e.g., Systolic/Diastolic Blood Pressure), and tracks same-timestamp collisions.
- **`graph_dsl.py`**: Typed JSON `GraphOp` algebra combining deterministic graph traversal with first-class `HYBRID_SEARCH` over `Qwen3-Embedding-0.6B` embeddings and BM25 lexical scoring.
- **`stratified_packer.py`**: Exact token-budget subgraph packer emitting machine-verifiable `#cert_N` receipts so downstream LLMs and clinicians know whether every matching record was included (`COMPLETE`), whether zero records exist across the entire bundle (`VERIFIED_ABSENCE`), or how many older records were omitted (`TRUNCATED`).
- **`router.py`, `train_router.py`**: Calibrated multi-label System One router (`0.84 ms` inference) trained strictly on the 80 development patients.

### `code/answer_demo/` — Planning, Generation & 3-Tier Verification
- **`agent.py` & `planner.py`**: `ContextRouterAgent` orchestrating graph caching, high-confidence planner bypass (`planner_shortcut_confidence=0.75`), `GraphOp` execution, stratified packing, cited answer generation, and bounded 1-shot repair.
- **`generation.py` & `generation_gateway.py`**: Structured claim/citation prompts, Tier-1 RFC 6901 + `#cert_N` resolution (`check_answer()`), and multi-provider gateway (OpenAI / AWS Bedrock / Portkey / local `Qwen3-8B`) with retries and spend tracking.
- **`verifier.py`**: Tier-2 exact `Decimal`, date, and polarity verification plus Tier-3 local `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` entailment (`LocalNLIVerifier`).

### `code/webapp/` — Interactive Clinical Workspace
- **`server.py`, `engine.py`, `chat_graph.py`, `ui_blocks.py`**: Local HTTP + LangGraph backend exposing `$0` local Preview mode, full verified Clinical Agent mode, declarative `ui_blocks[]` (dual-component temporal charts, tabbed active snapshots, 2-hop episode timelines, `#cert_N` proofs), and raw FHIR R4 inspection.
- **`frontend/`**: Calm monochrome React + TypeScript + Vite workspace with a persistent Clinical Context Bar, humanized LOINC/UCUM/ISO display formatters (preserving verbatim raw values in tooltips and source inspection), interactive SVG trend charts, and a slide-over RFC 6901 Source Inspector & Evidence Graph drawer.

## Dependency Flow

Dependencies flow strictly in one direction:

```text
code/data_eda/  ──►  code/retrieval/  ──►  code/answer_demo/  ──►  code/webapp/
```
