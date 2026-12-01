# `data_eda/` — FHIR R4 Ingestion & Lossless Normalization

Handles immutable FHIR R4 bundle snapshots, SHA-256 verification, lossless normalization, Base64 attachment decoding, cohort splitting, and real-world EHR adaptation:

- `evidence.py`: Immutable bundle snapshots, recursive reference resolution, and RFC 6901 JSON pointer verification.
- `normalize.py`: 17-type clinical projection isolating administrative/billing resources for on-demand inspection, plus lossless `text/*` Base64 decoding for `DocumentReference` and `DiagnosticReport` attachments.
- `mimic_fhir.py`: Zero-shot HL7 FHIR R4 NDJSON-to-Bundle adapter for PhysioNet MIMIC-IV-on-FHIR Demo v2.1.0.
- `dataset.py`, `split.py`, `splits.py`, `eda.py`: Open Synthea FHIR bundle acquisition, deterministic `80 / 32` dev/eval splitting, and cohort EDA.
