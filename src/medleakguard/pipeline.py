# SPDX-License-Identifier: Apache-2.0
"""End-to-end orchestration for public Python and CLI APIs."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sys
import time
from contextlib import suppress
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, cast

import pandas as pd
import psutil
import yaml

from medleakguard.audits import run_audits
from medleakguard.candidates import CandidatePair, generate_candidates
from medleakguard.config import AuditConfig
from medleakguard.fingerprints import file_sha256, fingerprint_manifest
from medleakguard.graph import build_evidence_graph
from medleakguard.io import ingest_manifest
from medleakguard.models import AuditResult, Finding, IngestResult, ValidationIssue
from medleakguard.privacy import PrivacyGuard
from medleakguard.provenance import write_provenance
from medleakguard.reporting import generate_report
from medleakguard.splitting import generate_safe_splits
from medleakguard.verification import (
    VerificationResult,
    VerificationStats,
    verify_candidates_with_stats,
)

FINDING_COLUMNS = [
    "finding_id",
    "finding_type",
    "relation",
    "status",
    "confidence",
    "sample_a",
    "sample_b",
    "component_id",
    "split_a",
    "split_b",
    "dataset_a",
    "dataset_b",
    "evidence",
    "thresholds",
    "detector_version",
    "recommended_action",
]


def _json_dump(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, default=str), encoding="utf-8")


def _atomic_parquet(frame: pd.DataFrame, path: Path) -> None:
    """Replace a Parquet artifact only after a complete temporary write."""

    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    frame.to_parquet(temporary, index=False)
    temporary.replace(path)


def _stable_hash(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class Auditor:
    """Execute MedLeakGuard stages for a validated configuration."""

    def __init__(self, config: AuditConfig) -> None:
        self.config = config
        self.run_dir = config.runtime.output_dir

    def _prepare(self) -> tuple[PrivacyGuard, logging.Logger]:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        privacy = PrivacyGuard(self.config.privacy, self.run_dir)
        logger = logging.getLogger(f"medleakguard.{id(self)}")
        logger.handlers.clear()
        logger.setLevel(logging.DEBUG if self.config.runtime.verbose else logging.INFO)
        handler = logging.FileHandler(self.run_dir / "run.log", encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        logger.addHandler(handler)
        logger.propagate = False
        if self.config.privacy.mode == "plain":
            logger.warning(
                "Privacy mode is plain; exported identifiers and paths may contain sensitive data."
            )
        if privacy.generated_key:
            logger.warning(
                "A local identifier key was generated; preserve it to obtain stable pseudonyms across runs."
            )
        return privacy, logger

    def validate(self) -> IngestResult:
        """Validate configuration, manifest, paths, and decoders."""

        return ingest_manifest(self.config, check_decode=True)

    def _fingerprint_with_cache(
        self,
        manifest: pd.DataFrame,
        privacy: PrivacyGuard,
        output: Path,
        logger: logging.Logger | None = None,
    ) -> tuple[pd.DataFrame, list[str], bool, int]:
        token_to_raw = {
            privacy.token(sample_id, "sample"): sample_id
            for sample_id in manifest["sample_id"].astype(str)
        }
        source_rows: list[dict[str, Any]] = []
        for source_row in manifest[["sample_id", "path"]].itertuples(index=False):
            path = Path(str(source_row.path))
            try:
                state = path.stat()
                size, mtime = state.st_size, state.st_mtime_ns
            except OSError:
                size, mtime = -1, -1
            source_rows.append(
                {
                    "sample_id": str(source_row.sample_id),
                    "sample_token": privacy.token(str(source_row.sample_id), "sample"),
                    "file_size": size,
                    "file_mtime_ns": mtime,
                }
            )
        reusable: dict[str, dict[str, Any]] = {}
        fingerprint_hash = self.config.stage_hash("fingerprint")
        if self.config.runtime.cache_mode == "reuse" and output.is_file():
            try:
                cached = pd.read_parquet(output)
                required = {
                    "sample_id",
                    "fingerprint_config_hash",
                    "file_size",
                    "file_mtime_ns",
                    "error",
                }
                if required <= set(cached.columns):
                    for cached_record in cached.to_dict(orient="records"):
                        if str(cached_record.get("fingerprint_config_hash")) == fingerprint_hash:
                            reusable[str(cached_record["sample_id"])] = cast(
                                dict[str, Any], cached_record
                            )
            except (OSError, ValueError, KeyError, TypeError):
                pass
        reused_records: dict[str, dict[str, Any]] = {}
        missing_ids: set[str] = set()
        states = {str(source["sample_token"]): source for source in source_rows}
        for token, raw_id in token_to_raw.items():
            cached_row = reusable.get(token)
            source_state = states[token]
            if (
                cached_row is not None
                and int(cached_row["file_size"]) == int(source_state["file_size"])
                and int(cached_row["file_mtime_ns"]) == int(source_state["file_mtime_ns"])
            ):
                restored = dict(cached_row)
                restored["sample_id"] = raw_id
                reused_records[raw_id] = restored
            else:
                missing_ids.add(raw_id)
        missing_manifest = manifest[manifest["sample_id"].astype(str).isin(missing_ids)]
        fingerprint_started = time.perf_counter()
        last_progress = fingerprint_started

        def fingerprint_progress(completed: int, total: int) -> None:
            nonlocal last_progress
            now = time.perf_counter()
            if (
                logger is not None
                and now - last_progress >= self.config.runtime.progress_interval_seconds
            ):
                rate = completed / max(now - fingerprint_started, 1e-12)
                remaining = (total - completed) / max(rate, 1e-12)
                logger.info(
                    "Fingerprint progress %d/%d images (%.1f images/s, ETA %.1f s).",
                    completed,
                    total,
                    rate,
                    remaining,
                )
                last_progress = now

        computed, _ = fingerprint_manifest(
            self.config, missing_manifest, progress_callback=fingerprint_progress
        )
        computed_records: dict[str, dict[str, Any]] = {
            str(computed_row["sample_id"]): cast(dict[str, Any], computed_row)
            for computed_row in computed.to_dict(orient="records")
        }
        records: list[dict[str, Any]] = []
        for sample_id in manifest["sample_id"].astype(str):
            record = reused_records.get(sample_id, computed_records.get(sample_id))
            if record is None:
                raise RuntimeError("fingerprint cache reconstruction omitted a configured sample")
            record = dict(record)
            record["config_hash"] = self.config.config_hash()
            record["fingerprint_config_hash"] = fingerprint_hash
            records.append(record)
        fingerprints = pd.DataFrame.from_records(records)
        errors = [
            str(value) for value in fingerprints["error"] if not pd.isna(value) and str(value)
        ]
        export = fingerprints.copy()
        export["sample_id"] = export["sample_id"].map(lambda value: privacy.token(value, "sample"))
        _atomic_parquet(export, output)
        reused_count = len(reused_records)
        return (
            fingerprints,
            errors,
            reused_count == len(manifest) and bool(len(manifest)),
            reused_count,
        )

    def ingest(self) -> Path:
        """Write the privacy-safe canonical manifest."""

        privacy, logger = self._prepare()
        result = self.validate()
        if result.errors:
            raise ValueError(f"manifest validation failed with {len(result.errors)} error(s)")
        output = self.run_dir / "canonical_manifest.parquet"
        privacy.sanitize_manifest(result.manifest).to_parquet(output, index=False)
        logger.info("Ingested %d samples.", len(result.manifest))
        return output

    def fingerprint(self) -> Path:
        """Write privacy-safe fingerprints for the configured manifest."""

        privacy, logger = self._prepare()
        ingest = ingest_manifest(self.config, check_decode=False)
        if ingest.errors:
            raise ValueError(f"manifest validation failed with {len(ingest.errors)} error(s)")
        output = self.run_dir / "fingerprints.parquet"
        fingerprints, errors, cache_hit, reused = self._fingerprint_with_cache(
            ingest.manifest, privacy, output, logger
        )
        logger.info(
            "Fingerprinting completed for %d samples with %d errors (cache_hit=%s).",
            len(fingerprints),
            len(errors),
            cache_hit,
        )
        if errors:
            raise ValueError(f"fingerprinting failed for {len(errors)} configured input file(s)")
        logger.info("Reused %d fingerprint records.", reused)
        return output

    def _sanitize_findings(self, findings: list[Finding], privacy: PrivacyGuard) -> pd.DataFrame:
        records = []
        for finding in findings:
            record = finding.to_record()
            for column in ("sample_a", "sample_b"):
                record[column] = privacy.token(record[column], "sample")
            if record["component_id"]:
                record["component_id"] = privacy.token(record["component_id"], "component")
            record["evidence"] = json.dumps(record["evidence"], sort_keys=True, default=str)
            record["thresholds"] = json.dumps(record["thresholds"], sort_keys=True, default=str)
            records.append(record)
        return pd.DataFrame(records, columns=FINDING_COLUMNS)

    def _fingerprint_set_hash(self, fingerprints: pd.DataFrame, privacy: PrivacyGuard) -> str:
        fields = ["raw_sha256", "pixel_sha256", "phash", "dhash", "whash", "error"]
        records = []
        for row in fingerprints.sort_values("sample_id").to_dict(orient="records"):
            records.append(
                {
                    "sample_id": privacy.token(str(row["sample_id"]), "sample"),
                    **{field: row.get(field, "") for field in fields},
                }
            )
        return _stable_hash(records)

    def _candidates_with_cache(
        self,
        fingerprints: pd.DataFrame,
        privacy: PrivacyGuard,
        output: Path,
    ) -> tuple[list[CandidatePair], dict[str, int], bool]:
        token_to_raw = {
            privacy.token(sample_id, "sample"): sample_id
            for sample_id in fingerprints["sample_id"].astype(str)
        }
        fingerprint_hash = self._fingerprint_set_hash(fingerprints, privacy)
        candidate_hash = self.config.stage_hash("candidates")
        if self.config.runtime.cache_mode == "reuse" and output.is_file():
            try:
                cached = pd.read_parquet(output)
                required = {
                    "sample_a",
                    "sample_b",
                    "source",
                    "distance",
                    "fingerprint_set_hash",
                    "candidate_config_hash",
                    "candidate_counts",
                }
                compatible = (
                    required <= set(cached.columns)
                    and (cached.empty or cached["fingerprint_set_hash"].eq(fingerprint_hash).all())
                    and (cached.empty or cached["candidate_config_hash"].eq(candidate_hash).all())
                )
                if compatible and not cached.empty:
                    candidates = []
                    for cached_record in cached.to_dict(orient="records"):
                        candidates.append(
                            CandidatePair(
                                token_to_raw[str(cached_record["sample_a"])],
                                token_to_raw[str(cached_record["sample_b"])],
                                str(cached_record["source"]),
                                float(cast(Any, cached_record["distance"])),
                            )
                        )
                    counts = json.loads(str(cached.iloc[0]["candidate_counts"]))
                    return candidates, {str(k): int(v) for k, v in counts.items()}, True
            except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
                pass
        candidates, counts = generate_candidates(fingerprints, self.config)
        records = [
            {
                "sample_a": privacy.token(pair.sample_a, "sample"),
                "sample_b": privacy.token(pair.sample_b, "sample"),
                "source": pair.source,
                "distance": pair.distance,
                "fingerprint_set_hash": fingerprint_hash,
                "candidate_config_hash": candidate_hash,
                "candidate_counts": json.dumps(counts, sort_keys=True),
            }
            for pair in candidates
        ]
        columns = [
            "sample_a",
            "sample_b",
            "source",
            "distance",
            "fingerprint_set_hash",
            "candidate_config_hash",
            "candidate_counts",
        ]
        _atomic_parquet(pd.DataFrame(records, columns=columns), output)
        return candidates, counts, False

    def _verification_pair_key(
        self,
        pair: CandidatePair,
        fingerprint_rows: dict[str, dict[str, Any]],
        privacy: PrivacyGuard,
    ) -> str:
        def signature(sample_id: str) -> list[Any]:
            row = fingerprint_rows[sample_id]
            return [
                row.get("pixel_sha256", ""),
                row.get("raw_sha256", ""),
                row.get("file_size", ""),
                row.get("file_mtime_ns", ""),
            ]

        return _stable_hash(
            {
                "sample_a": privacy.token(pair.sample_a, "sample"),
                "sample_b": privacy.token(pair.sample_b, "sample"),
                "source": pair.source,
                "distance": pair.distance,
                "left": signature(pair.sample_a),
                "right": signature(pair.sample_b),
                "verification": self.config.stage_hash("verification"),
            }
        )

    def _verification_record(
        self,
        result: VerificationResult,
        key: str,
        privacy: PrivacyGuard,
    ) -> dict[str, Any]:
        return {
            "pair_key": key,
            "sample_a": privacy.token(result.sample_a, "sample"),
            "sample_b": privacy.token(result.sample_b, "sample"),
            "status": result.status,
            "confidence": result.confidence,
            "relation": result.relation,
            "evidence": json.dumps(result.evidence, sort_keys=True, default=str),
            "verification_config_hash": self.config.stage_hash("verification"),
        }

    def _verification_from_record(
        self, row: dict[str, Any], token_to_raw: dict[str, str]
    ) -> VerificationResult:
        return VerificationResult(
            sample_a=token_to_raw[str(row["sample_a"])],
            sample_b=token_to_raw[str(row["sample_b"])],
            status=str(row["status"]),
            confidence=float(row["confidence"]),
            evidence=json.loads(str(row["evidence"])),
            relation=str(row["relation"]),
        )

    def _verification_with_cache(
        self,
        candidates: list[CandidatePair],
        manifest: pd.DataFrame,
        fingerprints: pd.DataFrame,
        privacy: PrivacyGuard,
        output: Path,
        logger: logging.Logger,
    ) -> tuple[list[VerificationResult], VerificationStats, int]:
        token_to_raw = {
            privacy.token(sample_id, "sample"): sample_id
            for sample_id in manifest["sample_id"].astype(str)
        }
        fingerprint_rows = cast(
            dict[str, dict[str, Any]], fingerprints.set_index("sample_id").to_dict(orient="index")
        )
        keys = [self._verification_pair_key(pair, fingerprint_rows, privacy) for pair in candidates]
        cached_rows: dict[str, dict[str, Any]] = {}
        cache_root = self.run_dir / ".cache" / "verification"
        cache_root.mkdir(parents=True, exist_ok=True)
        sources = [output, *sorted(cache_root.glob("part-*.parquet"))]
        if self.config.runtime.cache_mode == "reuse":
            for source in sources:
                if not source.is_file():
                    continue
                try:
                    frame = pd.read_parquet(source)
                    required = {
                        "pair_key",
                        "sample_a",
                        "sample_b",
                        "status",
                        "confidence",
                        "relation",
                        "evidence",
                        "verification_config_hash",
                    }
                    if required <= set(frame.columns):
                        for cached_record in frame.to_dict(orient="records"):
                            if str(
                                cached_record["verification_config_hash"]
                            ) == self.config.stage_hash("verification"):
                                cached_rows[str(cached_record["pair_key"])] = cast(
                                    dict[str, Any], cached_record
                                )
                except (OSError, ValueError, KeyError, TypeError):
                    continue
        reused: dict[str, VerificationResult] = {}
        missing: list[CandidatePair] = []
        missing_keys: list[str] = []
        for pair, key in zip(candidates, keys, strict=True):
            row = cached_rows.get(key)
            if row is not None:
                with suppress(KeyError, ValueError, TypeError, json.JSONDecodeError):
                    reused[key] = self._verification_from_record(row, token_to_raw)
            if key not in reused:
                missing.append(pair)
                missing_keys.append(key)
        started = time.perf_counter()
        last_progress = started
        completed_count = 0
        checkpoint_records: list[dict[str, Any]] = []
        checkpoint_start = 0
        checkpoint_size = max(self.config.verification.chunk_size, 4096)

        def flush_checkpoint() -> None:
            if self.config.runtime.cache_mode == "off" or not checkpoint_records:
                return
            _atomic_parquet(
                pd.DataFrame(checkpoint_records),
                cache_root / f"part-{checkpoint_start:012d}.parquet",
            )
            checkpoint_records.clear()

        def save_chunk(start: int, values: list[VerificationResult]) -> None:
            nonlocal last_progress, completed_count, checkpoint_start
            chunk_keys = missing_keys[start : start + len(values)]
            records = [
                self._verification_record(result, key, privacy)
                for result, key in zip(values, chunk_keys, strict=True)
            ]
            if self.config.runtime.cache_mode != "off":
                if not checkpoint_records:
                    checkpoint_start = start
                checkpoint_records.extend(records)
                if len(checkpoint_records) >= checkpoint_size:
                    flush_checkpoint()
            completed_count += len(values)
            now = time.perf_counter()
            if now - last_progress >= self.config.runtime.progress_interval_seconds:
                rate = completed_count / max(now - started, 1e-12)
                remaining = (len(missing) - completed_count) / max(rate, 1e-12)
                logger.info(
                    "Verification progress %d/%d computed pairs (%.1f pairs/s, ETA %.1f s).",
                    completed_count,
                    len(missing),
                    rate,
                    remaining,
                )
                last_progress = now

        computed, stats = verify_candidates_with_stats(
            missing,
            manifest,
            fingerprints,
            self.config,
            on_chunk=save_chunk,
        )
        flush_checkpoint()
        computed_by_key = dict(zip(missing_keys, computed, strict=True))
        results = [reused.get(key, computed_by_key.get(key)) for key in keys]
        if any(value is None for value in results):
            raise RuntimeError("verification cache reconstruction omitted a candidate pair")
        verified = [value for value in results if value is not None]
        records = [
            self._verification_record(result, key, privacy)
            for result, key in zip(verified, keys, strict=True)
        ]
        columns = [
            "pair_key",
            "sample_a",
            "sample_b",
            "status",
            "confidence",
            "relation",
            "evidence",
            "verification_config_hash",
        ]
        _atomic_parquet(pd.DataFrame(records, columns=columns), output)
        stats.total_pairs = len(candidates)
        return verified, stats, len(reused)

    def run(self) -> AuditResult:
        """Run ingestion through provenance and return the generated artifacts."""

        started = datetime.now(timezone.utc)
        timer = time.perf_counter()
        process = psutil.Process(os.getpid())
        privacy, logger = self._prepare()
        logger.info("Starting MedLeakGuard v0.1.0 with seed %d.", self.config.runtime.seed)

        resolved_config_path = self.run_dir / "resolved_config.yaml"
        resolved_config_path.write_text(
            yaml.safe_dump(self.config.resolved_dict(), sort_keys=False), encoding="utf-8"
        )
        ingest_start = time.perf_counter()
        ingest = ingest_manifest(self.config, check_decode=False)
        ingest_seconds = time.perf_counter() - ingest_start
        validation_path = self.run_dir / "validation_issues.json"
        _json_dump(
            validation_path,
            [
                {
                    "severity": issue.severity,
                    "code": issue.code,
                    "message": issue.message,
                }
                for issue in ingest.issues
            ],
        )
        if ingest.errors:
            logger.error("Validation failed with %d errors.", len(ingest.errors))
            raise ValueError(
                f"manifest validation failed with {len(ingest.errors)} error(s); "
                f"see {validation_path}"
            )
        manifest = ingest.manifest
        sanitized_manifest = privacy.sanitize_manifest(manifest)
        canonical_path = self.run_dir / "canonical_manifest.parquet"
        sanitized_manifest.to_parquet(canonical_path, index=False)

        fingerprints_path = self.run_dir / "fingerprints.parquet"
        fingerprint_start = time.perf_counter()
        fingerprints, fingerprint_errors, fingerprint_cache_hit, fingerprint_reused = (
            self._fingerprint_with_cache(manifest, privacy, fingerprints_path, logger)
        )
        fingerprint_seconds = time.perf_counter() - fingerprint_start
        if fingerprint_errors:
            ingest.issues.extend(
                ValidationIssue(
                    "error",
                    "decode_failed",
                    "a configured image could not be decoded during fingerprinting",
                )
                for _ in fingerprint_errors
            )
            _json_dump(
                validation_path,
                [
                    {"severity": issue.severity, "code": issue.code, "message": issue.message}
                    for issue in ingest.issues
                ],
            )
            logger.error("Fingerprint decoding failed for %d files.", len(fingerprint_errors))
            raise ValueError(
                f"fingerprinting failed for {len(fingerprint_errors)} configured input file(s); "
                f"see {validation_path}"
            )
        candidates_path = self.run_dir / "candidates.parquet"
        candidate_start = time.perf_counter()
        candidates, candidate_counts, candidate_cache_hit = self._candidates_with_cache(
            fingerprints, privacy, candidates_path
        )
        candidate_seconds = time.perf_counter() - candidate_start
        logger.info(
            "Candidate generation completed: %d unique pairs in %.3f seconds (cache_hit=%s).",
            candidate_counts.get("unique", 0),
            candidate_seconds,
            candidate_cache_hit,
        )
        verified_path = self.run_dir / "verified_pairs.parquet"
        verification_start = time.perf_counter()
        verified, verification_stats, verification_cache_hits = self._verification_with_cache(
            candidates, manifest, fingerprints, privacy, verified_path, logger
        )
        verification_seconds = time.perf_counter() - verification_start
        logger.info(
            "Verification completed: %d pairs, %d reused, %d computed in %.3f seconds.",
            len(verified),
            verification_cache_hits,
            verification_stats.computed_pairs,
            verification_seconds,
        )
        audit_start = time.perf_counter()
        evidence_graph = build_evidence_graph(manifest, verified, self.config)
        tables = run_audits(
            manifest, verified, evidence_graph, self.config, ingest.available_checks
        )
        audit_seconds = time.perf_counter() - audit_start

        conflict_components = {
            finding.component_id for finding in tables.findings if finding.finding_type == "L6"
        }
        split_start = time.perf_counter()
        split_result = generate_safe_splits(
            manifest, evidence_graph, self.config, conflict_components
        )
        split_seconds = time.perf_counter() - split_start
        safe_splits = split_result.assignments.copy()
        safe_splits["sample_id"] = safe_splits["sample_id"].map(
            lambda value: privacy.token(value, "sample")
        )
        safe_splits["component_id"] = safe_splits["component_id"].map(
            lambda value: privacy.token(value, "component")
        )

        findings = self._sanitize_findings(tables.findings, privacy)
        clusters = tables.duplicate_clusters.copy()
        if not clusters.empty:
            clusters["sample_id"] = clusters["sample_id"].map(
                lambda value: privacy.token(value, "sample")
            )
            clusters["component_id"] = clusters["component_id"].map(
                lambda value: privacy.token(value, "component")
            )
        entities = tables.entity_fragmentation.copy()
        if not entities.empty:
            entities["entity_id"] = entities.apply(
                lambda row: privacy.token(
                    row["entity_id"], str(row["entity_type"]).removesuffix("_id")
                ),
                axis=1,
            )

        paths = {
            "resolved_config": resolved_config_path,
            "canonical_manifest": canonical_path,
            "fingerprints": fingerprints_path,
            "candidates": candidates_path,
            "verified_pairs": verified_path,
            "findings": self.run_dir / "findings.csv",
            "duplicate_clusters": self.run_dir / "duplicate_clusters.csv",
            "entity_fragmentation": self.run_dir / "entity_fragmentation.csv",
            "cross_dataset_overlap": self.run_dir / "cross_dataset_overlap.csv",
            "split_metrics": self.run_dir / "split_metrics.json",
            "audit_summary": self.run_dir / "audit_summary.json",
            "safe_splits": self.run_dir / "safe_splits.csv",
            "conflict_report": self.run_dir / "split_conflicts.json",
            "validation_issues": validation_path,
            "run_log": self.run_dir / "run.log",
            "stage_state": self.run_dir / "stage_state.json",
        }
        findings.to_csv(paths["findings"], index=False)
        clusters.to_csv(paths["duplicate_clusters"], index=False)
        entities.to_csv(paths["entity_fragmentation"], index=False)
        tables.cross_dataset_overlap.to_csv(paths["cross_dataset_overlap"], index=False)
        safe_splits.to_csv(paths["safe_splits"], index=False)
        _json_dump(paths["conflict_report"], split_result.conflicts)
        _json_dump(
            paths["stage_state"],
            {
                "configuration_hash": self.config.config_hash(),
                "samples": len(manifest),
                "resolved_workers": self.config.runtime.resolved_workers,
                "fingerprint_cache_hit": fingerprint_cache_hit,
                "fingerprint_records_reused": fingerprint_reused,
                "candidate_cache_hit": candidate_cache_hit,
                "candidate_counts": candidate_counts,
                "verified_pairs": len(verified),
                "verification_cache_hits": verification_cache_hits,
                "verification_computed_pairs": verification_stats.computed_pairs,
                "image_cache_hits": verification_stats.image_cache_hits,
                "image_cache_misses": verification_stats.image_cache_misses,
                "stage_seconds": {
                    "ingest": ingest_seconds,
                    "fingerprint": fingerprint_seconds,
                    "candidates": candidate_seconds,
                    "verification": verification_seconds,
                    "audit_graph": audit_seconds,
                    "splitting": split_seconds,
                },
            },
        )

        elapsed = time.perf_counter() - timer
        peak_memory_mb = process.memory_info().rss / (1024 * 1024)
        metrics = dict(tables.split_metrics)
        metrics["safe_split_diagnostics"] = split_result.diagnostics
        metrics["candidate_counts"] = candidate_counts
        metrics["verified_pairs"] = len(verified)
        metrics["fingerprint_errors"] = len(fingerprint_errors)
        metrics["fingerprint_cache_hit"] = fingerprint_cache_hit
        metrics["fingerprint_records_reused"] = fingerprint_reused
        metrics["fingerprint_seconds"] = fingerprint_seconds
        metrics["fingerprint_images_per_second"] = (len(manifest) - fingerprint_reused) / max(
            fingerprint_seconds, 1e-12
        )
        metrics["candidate_cache_hit"] = candidate_cache_hit
        metrics["candidate_seconds"] = candidate_seconds
        metrics["candidate_pairs_per_second"] = candidate_counts.get("unique", 0) / max(
            candidate_seconds, 1e-12
        )
        metrics["verification_seconds"] = verification_seconds
        metrics["verification_cache_hits"] = verification_cache_hits
        metrics["verification_computed_pairs"] = verification_stats.computed_pairs
        metrics["verification_pairs_per_second"] = verification_stats.computed_pairs / max(
            verification_stats.elapsed_seconds, 1e-12
        )
        metrics["image_cache_hits"] = verification_stats.image_cache_hits
        metrics["image_cache_misses"] = verification_stats.image_cache_misses
        metrics["image_cache_evictions"] = verification_stats.image_cache_evictions
        metrics["resolved_workers"] = self.config.runtime.resolved_workers
        metrics["stage_seconds"] = {
            "ingest": ingest_seconds,
            "fingerprint": fingerprint_seconds,
            "candidates": candidate_seconds,
            "verification": verification_seconds,
            "audit_graph": audit_seconds,
            "splitting": split_seconds,
        }
        metrics["runtime_seconds"] = elapsed
        metrics["peak_memory_mb"] = peak_memory_mb
        _json_dump(paths["split_metrics"], metrics)
        summary = dict(tables.audit_summary)
        summary["metrics"] = metrics
        summary["configuration_hash"] = self.config.config_hash()
        summary["seed"] = self.config.runtime.seed
        _json_dump(paths["audit_summary"], summary)

        report_path = self.run_dir / "audit_report.html"
        generate_report(
            report_path,
            self.run_dir / "figures",
            title=self.config.reporting.title,
            summary=summary,
            metrics=metrics,
            findings=findings,
            clusters=clusters,
            entities=entities,
            cross_dataset=tables.cross_dataset_overlap,
            safe_splits=safe_splits,
            split_diagnostics=split_result.diagnostics,
            config_hash=self.config.config_hash(),
            seed=self.config.runtime.seed,
            command=" ".join(sys.argv),
            runtime_seconds=elapsed,
            peak_memory_mb=peak_memory_mb,
        )
        paths["report"] = report_path
        paths["figure_findings"] = self.run_dir / "figures" / "finding_counts.html"
        paths["figure_splits"] = self.run_dir / "figures" / "safe_split_distribution.html"
        logger.info(
            "Completed audit: %d samples, %d findings, %.3f seconds.",
            len(manifest),
            len(findings),
            elapsed,
        )
        input_hash = (
            file_sha256(self.config.input.manifest)
            if self.config.input.manifest is not None and self.config.input.manifest.is_file()
            else None
        )
        sample_tokens = {
            sample_id: privacy.token(sample_id, "sample")
            for sample_id in manifest["sample_id"].astype(str)
        }
        provenance_path = self.run_dir / "provenance_manifest.json"
        write_provenance(
            provenance_path,
            config=self.config,
            manifest=manifest,
            fingerprints=fingerprints,
            exported_sample_ids=sample_tokens,
            output_paths=paths,
            input_manifest_hash=input_hash,
            started_at=started,
        )
        paths["provenance"] = provenance_path
        return AuditResult(
            run_dir=self.run_dir,
            outputs=paths,
            metrics=metrics,
            findings_count=len(findings),
            report_path=report_path,
        )
