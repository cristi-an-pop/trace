# Synthea cohort EDA

Source commit: `84f59805d481b9f01f3141ef39e68bdbbeb80132`. 112 patients; all 114 extracted file hashes verified.

## Token and record distributions

| Measure | Min | Median | P90 (nearest rank) | Max |
|---|---:|---:|---:|---:|
| resources | 32.0 | 588.5 | 1,253.0 | 19,020.0 |
| raw_tokens | 23,843.0 | 669,996.0 | 1,364,899.0 | 17,092,858.0 |
| minified_tokens | 17,452.0 | 499,521.0 | 1,035,989.0 | 12,743,784.0 |
| encounter_days | 1.0 | 32.0 | 87.0 | 377.0 |
| encounter_span_days | 0.0 | 8,369.5 | 21,474.0 | 30,415.0 |

![Token distributions](token-distributions.png)

![Encounter coverage](encounter-coverage.png)

## Quality and scope

- Different-value candidate collision groups: 172 across 9 patients.
- Collision grouping: same subject, encounter, coding set, instant, status, unit/comparator, and recorded method/specimen/bodySite. These are review candidates, not proven contradictions or duplicate errors.
- Missing top-level valueQuantity can be valid categorical/component data. Missing full effectiveDateTime can be an alternate FHIR timing representation. These counts identify reader coverage gaps, not conformance failures.
- Reference forms are classified, not fully resolved. Conditional references are not counted as broken links.
- Decoded note tokens include only inline text/plain DocumentReference attachments, not all narrative fields. They overlap content encoded in raw JSON and cannot be added to bundle totals.
- Minification preserves all fields but is not clinical normalization or evidence compression. Token counts exclude instructions, query, chat framing, and output reserve; context-window overflow requires those additional budgets.
- Whole-cohort exploratory analysis is disclosed; future patient splits are not untouched external validation.

## Common longitudinal observation candidates

| Code | Display | Patients | Patients with ≥2 distinct instants |
|---|---|---:|---:|
| 29463-7 | Body Weight | 112 | 111 |
| 72166-2 | Tobacco smoking status | 112 | 111 |
| 72514-3 | Pain severity - 0-10 verbal numeric rating [Score] - Reported | 112 | 111 |
| 8302-2 | Body Height | 112 | 111 |
| 85354-9 | Blood pressure panel with all children optional | 112 | 111 |
| 8867-4 | Heart rate | 112 | 111 |
| 9279-1 | Respiratory rate | 112 | 111 |
| 39156-5 | Body mass index (BMI) [Ratio] | 107 | 107 |
| 6690-2 | Leukocytes [#/volume] in Blood by Automated count | 112 | 90 |
| 718-7 | Hemoglobin [Mass/volume] in Blood | 112 | 90 |
| 777-3 | Platelets [#/volume] in Blood by Automated count | 112 | 90 |
| 785-6 | MCH [Entitic mass] by Automated count | 112 | 90 |
| 786-4 | MCHC [Entitic Mass/volume] in Red Blood Cells by Automated count | 112 | 90 |
| 787-2 | MCV [Entitic mean volume] in Red Blood Cells by Automated count | 112 | 90 |
| 788-0 | Erythrocyte [DistWidth] in Blood by Automated count | 112 | 90 |
| 789-8 | Erythrocytes [#/volume] in Blood by Automated count | 112 | 90 |
| 4544-3 | Hematocrit [Volume Fraction] of Blood by Automated count | 112 | 89 |
| 32207-3 | Platelet distribution width [Entitic volume] in Blood by Automated count | 112 | 88 |
| 32623-1 | Platelet [Entitic mean volume] in Blood by Automated count | 112 | 88 |
| 93025-5 | Protocol for Responding to and Assessing Patients' Assets, Risks, and Experiences [PRAPARE] | 89 | 87 |

Counts alone do not establish clinical comparability or answerability. Review statuses, units, scope, and source fields before labeling questions.

## Reproduction

```sh
uv run --with-requirements requirements-eda.txt python scripts/analyze_synthea.py
```

See summary.json for tokenizer, package versions, source/script hashes, denominators, statuses, and threshold counts; patients.csv, resources.csv, observation-codes.csv, and collisions.json provide drill-down data.
