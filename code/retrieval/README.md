# `retrieval/` — Deterministic Temporal Graph, Query Algebra & Stratified Packing

Implements TRACE's deterministic clinical routing and proof-carrying context packing layer:

- `fhir_graph.py`: Generic schema-driven `PatientTemporalGraph` (recursive references, `DURING_ENCOUNTER` containment, `NEXT_READING` numeric/component series + collision detection, `verbalize_node()`).
- `graph_dsl.py`: 6-operator typed query algebra (`ACTIVE_SNAPSHOT`, `TEMPORAL_SERIES`, `NEIGHBORHOOD`, `CONCEPT_FILTER`, `HYBRID_SEARCH`, `UNINDEXED_SCAN`) and deterministic plan compiler.
- `stratified_packer.py`: Adaptive token-budget subgraph packer emitting citable `#cert_N` completeness certificates (`VERIFIED_ABSENCE`, `COMPLETE`, `TRUNCATED`).
- `router.py`, `train_router.py`: Sub-millisecond calibrated System One multi-label query router.
- `embeddings.py`, `retrieval.py`, `fhir_tools.py`: `Qwen3-Embedding-0.6B` dense retrieval, BM25 lexical search, and bounded FHIR inspection helpers.
- `eval_benchmark*.py`, `eval_verifier_calibration_posthoc.py`, `plot_milestone3_paper.py`: Reproducible retrieval benchmarks, offline verifier calibration audit, and publication plotting scripts.
