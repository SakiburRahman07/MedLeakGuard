# Architecture

The pipeline is intentionally stage-oriented:

1. **Ingest** validates a canonical manifest while retaining raw identifiers only in memory.
2. **Fingerprint** computes versioned raw, decoded-pixel, and perceptual evidence.
3. **Candidates** groups exact hashes and searches perceptual hashes through a BK-tree.
4. **Verification** computes deterministic SSIM/NCC and optional orientation, ORB, or embedding evidence.
5. **Graph** connects samples to typed identity/provenance nodes and image relations.
6. **Audits** emit L0–L9 findings and separate distribution/shortcut diagnostics.
7. **Splitting** assigns indivisible hard components through deterministic greedy/local search.
8. **Reporting/provenance** export privacy-safe tables, an offline HTML report, and hashes.

Hard relations are raw/pixel equality, configured identities and derivations, or near-image
pairs satisfying the configured two-signal verification policy. Soft and ambiguous edges
remain visible but do not merge split components.

Core processing is local and CPU-compatible. Optional providers implement explicit
interfaces and import their stacks only when enabled.

Fingerprint Parquet caches are reused only when the resolved configuration hash,
pseudonymous sample set, file size, and nanosecond modification time all match. Perceptual
BK-tree results are deterministically capped per sample so dense hash regions cannot
degenerate into an implicit all-pairs workload.
