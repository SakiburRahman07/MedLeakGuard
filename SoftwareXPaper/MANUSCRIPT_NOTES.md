# MedLeakGuard SoftwareX manuscript notes

## Paper configuration record

- Article type: Original Software Publication
- Target journal: SoftwareX
- Language: English
- Output: LaTeX using the supplied `elsarticle` template
- Target length: approximately 3,000 words and below the supplied 4,000-word ceiling
- Software version: MedLeakGuard v0.1.0
- Repository: <https://github.com/SakiburRahman07/MedLeakGuard>
- Authors: Md Sakibur Rahman; Md Kawsarul Islam Zunayed
- Citation style: numbered Elsevier style
- Evidence policy: repository code, generated outputs, verified literature, and no
  unexecuted experiment results

## Section outline

1. Motivation and significance: define medical-imaging leakage, explain nested clinical
   identities and shortcuts, position related software, and state the integrated gap.
2. Software description: ingestion and privacy, image evidence, candidate verification,
   graph audits, safe splitting, reporting, interfaces, and provenance.
3. Illustrative example: reproduce the 36-sample synthetic demo and report its actual
   findings and split invariants.
4. Impact: explain the research workflow enabled by the tool, distinguish it from related
   packages, report restrained engineering evidence, and state limitations.
5. Conclusions: summarize the software's evidence contract and identify the next
   validation work.

## Claim-evidence map

| Claim | Evidence | Status |
|---|---|---|
| MedLeakGuard exposes a CLI and Python API for a complete audit | `src/medleakguard/cli.py`, `pipeline.py`, `__init__.py` | Supported |
| The pipeline validates manifests and computes exact and perceptual evidence | `io.py`, `fingerprints.py`, `candidates.py`, `verification.py` | Supported |
| Hard graph components are not divided by the splitter | `splitting.py`; zero component violations in `outputs/demo/safe_splits.csv` | Supported |
| The demo recovered five declared injected image pairs | `outputs/demo/synthetic_source/ground_truth.json` joined to `findings.csv` | Supported as a functional example |
| The demo processed 36 samples in 17.44 s and formed 15 hard components | `outputs/demo/audit_summary.json`, `split_metrics.json` | Supported for this run only |
| Public demo outputs pseudonymize configured identities | `privacy.py`; integration privacy test; local identifier scan | Supported with caveat |
| HMAC output anonymizes medical images | Images can retain identity and operational paths may remain in configuration/provenance | Not claimed |
| The current quick benchmark establishes detector accuracy | Too few test positives for several transformations | Not claimed |
| MedLeakGuard outperforms other leakage tools | No completed baseline comparison | Not claimed |
| Real medical datasets and downstream models have been evaluated | Configurations exist, but no result artifacts exist | Not claimed |

## Required author edits before submission

- Replace the affiliation placeholder.
- Identify the corresponding author and provide the email address.
- Provide the maintained support email for metadata item C8.
- Confirm CRediT roles for both authors.
- Add the correct funding statement.
- Confirm the declaration of competing interest.
- Regenerate outputs from the final release commit.
- Create an immutable `v0.1.0` release and replace the commit URL with the release URL or DOI
  if the journal requests it.

## Self-review

- Terminology is consistent: finding, relation, hard component, soft evidence, repaired
  split, and pseudonymization have distinct meanings.
- The approximate narrative word count is 2,574, excluding tables, figures, code, metadata,
  declarations, and references.
- The manuscript does not call the synthetic demo a clinical evaluation.
- Thresholds are described as configurable starting policies.
- DataSAIL is presented as a biomolecularly evaluated, similarity-aware splitter, not as an
  image leakage auditor.
- No paper-scale benchmark, baseline, ablation, real-data, or model-impact result is
  invented.
- Remaining scientific weakness: external medical-dataset validation is future work.

## Editorial and structural validation

- The prose received a humanization pass after technical drafting. Formulaic transitions,
  promotional wording, dash-heavy constructions, and unsupported certainty were removed.
- All 16 citation keys used in the text have matching bibliography entries; there are no
  unused bibliography entries.
- LaTeX brace counts match, and all environments are properly nested.
- No instructions or example-author text from the supplied template remain.
- A TeX engine was not installed in the local environment, so PDF compilation and visual
  inspection remain to be run on Overleaf or a machine with a LaTeX distribution.
