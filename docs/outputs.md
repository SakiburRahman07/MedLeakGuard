# Outputs and metrics

`findings.csv` contains a stable finding ID, L0–L9 type, relation, hard/soft/ambiguous
status, confidence, pseudonymous endpoints, split/dataset context, evidence, thresholds,
detector version, and recommendation.

`safe_splits.csv` maps pseudonymous samples to their original and safe assignments,
component, movement status, and quarantine reason. Every component has exactly one safe
split.

Metrics include:

- `SCR_r(A→B)`: unique samples in B connected to any sample in A by relation r, divided by |B|.
- Entity fragmentation: entities appearing in multiple splits divided by observed entities.
- Cross-split edge rate by relation.
- Conflicting-label hard components divided by observed duplicate/entity components.
- Provenance completeness globally and per dataset.
- Split sizes, class/site diagnostics, moved and quarantined samples.
- In experiments, `ΔM = M_naive - M_safe`.

Finding tables can be empty while retaining their schema. Unavailable checks are explicit in
`audit_summary.json` and the HTML report.

