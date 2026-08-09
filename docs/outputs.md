# Outputs and metrics

`findings.csv` contains a stable finding ID, L0–L9 type, relation, hard/soft/ambiguous
status, confidence, pseudonymous endpoints, split/dataset context, evidence, thresholds,
detector version, and recommendation.

`safe_splits.csv` maps pseudonymous samples to their original and safe assignments,
component, movement status, and quarantine reason. Every component has exactly one safe
split.

`candidates.parquet` and `verified_pairs.parquet` contain pseudonymous endpoints and
machine-readable detector state. They allow compatible runs to resume without repeating
candidate search or pair verification. Interrupted checkpoints under `.cache/verification`
also contain pseudonyms rather than raw paths or identifiers.

Metrics include:

- `SCR_r(A→B)`: unique samples in B connected to any sample in A by relation r, divided by |B|.
- Entity fragmentation: entities appearing in multiple splits divided by observed entities.
- Cross-split edge rate by relation.
- Conflicting-label hard components divided by observed duplicate/entity components.
- Provenance completeness globally and per dataset.
- Split sizes, class/site diagnostics, moved and quarantined samples.
- In experiments, `ΔM = M_naive - M_safe`.

Runtime metrics additionally record stage times, resolved workers, pair throughput,
fingerprint/verification reuse, and decoded image-cache hits, misses, and evictions.

Finding tables can be empty while retaining their schema. Unavailable checks are explicit in
`audit_summary.json` and the HTML report.
