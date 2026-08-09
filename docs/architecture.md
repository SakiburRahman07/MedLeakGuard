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

Fingerprint rows are reused independently using a stage hash, pseudonymous sample ID, file
size, and nanosecond modification time. Candidate and verification caches have their own
stage hashes, so reporting and splitting changes do not invalidate detector evidence.
Verification writes atomic pseudonymous checkpoint parts and reconstructs results in the
original candidate order.

Identical BK-tree values share one node instead of forming a zero-distance chain. Queries are
bounded deterministically by `(distance, sample_id)`. Fingerprinting and verification use
ordered process pools, one numerical thread per worker, and byte-bounded exact-array LRU
caches. These resource settings do not change hashes, SSIM/NCC, thresholds, or evidence.
