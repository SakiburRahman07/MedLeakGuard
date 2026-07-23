# SPDX-License-Identifier: Apache-2.0
"""End-to-end orchestration for public Python and CLI APIs."""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, cast

import pandas as pd
import psutil
import yaml

from medleakguard.audits import run_audits
from medleakguard.candidates import generate_candidates
from medleakguard.config import AuditConfig
from medleakguard.fingerprints import file_sha256, fingerprint_manifest
from medleakguard.graph import build_evidence_graph
from medleakguard.io import ingest_manifest
from medleakguard.models import AuditResult, Finding, IngestResult
from medleakguard.privacy import PrivacyGuard
from medleakguard.provenance import write_provenance
from medleakguard.reporting import generate_report
from medleakguard.splitting import generate_safe_splits
from medleakguard.verification import verify_candidates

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
    ) -> tuple[pd.DataFrame, list[str], bool]:
        token_to_raw = {
            privacy.token(sample_id, "sample"): sample_id
            for sample_id in manifest["sample_id"].astype(str)
        }
        if output.is_file():
            try:
                cached = pd.read_parquet(output)
                required = {
                    "sample_id",
                    "config_hash",
                    "file_size",
                    "file_mtime_ns",
                    "error",
                }
                if required <= set(cached.columns):
                    source_state = {
                        privacy.token(str(row["sample_id"]), "sample"): (
                            Path(str(row["path"])).stat().st_size,
                            Path(str(row["path"])).stat().st_mtime_ns,
                        )
                        for _, row in manifest.iterrows()
                    }
                    config_matches = (
                        cached["config_hash"].astype(str).eq(self.config.config_hash()).all()
                    )
                    sources_match = all(
                        (int(row["file_size"]), int(row["file_mtime_ns"]))
                        == source_state.get(str(row["sample_id"]))
                        for _, row in cached.iterrows()
                    )
                    if (
                        set(cached["sample_id"].astype(str)) == set(token_to_raw)
                        and config_matches
                        and sources_match
                    ):
                        restored = cached.copy()
                        restored["sample_id"] = restored["sample_id"].map(token_to_raw)
                        errors = [
                            str(value)
                            for value in restored["error"]
                            if not pd.isna(value) and str(value)
                        ]
                        return restored, errors, True
            except (OSError, ValueError, KeyError, TypeError):
                pass
        fingerprints, errors = fingerprint_manifest(self.config, manifest)
        export = fingerprints.copy()
        export["sample_id"] = export["sample_id"].map(lambda value: privacy.token(value, "sample"))
        export.to_parquet(output, index=False)
        return fingerprints, errors, False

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
        ingest = self.validate()
        if ingest.errors:
            raise ValueError(f"manifest validation failed with {len(ingest.errors)} error(s)")
        output = self.run_dir / "fingerprints.parquet"
        fingerprints, errors, cache_hit = self._fingerprint_with_cache(
            ingest.manifest, privacy, output
        )
        logger.info(
            "Fingerprinting completed for %d samples with %d errors (cache_hit=%s).",
            len(fingerprints),
            len(errors),
            cache_hit,
        )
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
        return cast(pd.DataFrame, pd.DataFrame(records, columns=FINDING_COLUMNS))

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
        ingest = self.validate()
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
        fingerprints, fingerprint_errors, fingerprint_cache_hit = self._fingerprint_with_cache(
            manifest, privacy, fingerprints_path
        )
        fingerprint_seconds = time.perf_counter() - fingerprint_start
        candidates, candidate_counts = generate_candidates(fingerprints, self.config)
        verified = verify_candidates(candidates, manifest, fingerprints, self.config)
        evidence_graph = build_evidence_graph(manifest, verified, self.config)
        tables = run_audits(
            manifest, verified, evidence_graph, self.config, ingest.available_checks
        )

        conflict_components = {
            finding.component_id for finding in tables.findings if finding.finding_type == "L6"
        }
        split_result = generate_safe_splits(
            manifest, evidence_graph, self.config, conflict_components
        )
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
                "fingerprint_cache_hit": fingerprint_cache_hit,
                "candidate_counts": candidate_counts,
                "verified_pairs": len(verified),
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
        metrics["fingerprint_seconds"] = fingerprint_seconds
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
