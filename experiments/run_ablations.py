# SPDX-License-Identifier: Apache-2.0
"""Execute one-factor MedLeakGuard ablations from a base audit config."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from medleakguard import AuditConfig, Auditor


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/ablations"))
    args = parser.parse_args()
    base = AuditConfig.from_yaml(args.config)
    profiles = [
        "full",
        "no_pixel_hash",
        "no_pair_verification",
        "no_embeddings",
        "no_identity_metadata",
        "no_graph_grouping",
        "no_local_optimizer",
    ]
    summaries = {}
    for profile in profiles:
        config = base.model_copy(deep=True)
        config.runtime.output_dir = (args.output / profile).resolve()
        if profile == "no_pixel_hash":
            config.fingerprints.pixel_sha256 = False
        elif profile == "no_pair_verification":
            config.verification.enabled = False
        elif profile == "no_embeddings":
            config.fingerprints.embedding_provider = "none"
        elif profile == "no_identity_metadata":
            config.splitting.hard_identity_columns = []
        elif profile == "no_graph_grouping":
            config.splitting.use_graph_components = False
        elif profile == "no_local_optimizer":
            config.splitting.local_iterations = 0
        result = Auditor(config).run()
        summaries[profile] = {
            "findings": result.findings_count,
            "metrics": result.metrics,
            "report": str(result.report_path),
        }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "ablation_summary.json").write_text(
        json.dumps(summaries, indent=2, default=str), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
