# Baselines and ablations

Built-in baseline calculations cover raw SHA-256, decoded-pixel SHA-256, pHash, and
scikit-learn group-aware splitting. Optional adapters import Cleanlab or Deepchecks only
when their supported public interfaces are installed.

DataSAIL targets entity-aware splitting for supported biological data representations. It
is not used as an image-near-duplicate detector in v0.1.0 because that would be an unfair
interface mismatch.

Ablation profiles disable pixel hash, pair verification, embeddings, identity metadata,
graph grouping, or local split improvement one at a time. Report candidate counts and hard
components alongside accuracy metrics so changed semantics remain visible.

