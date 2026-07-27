# SPDX-License-Identifier: Apache-2.0
"""Command-line interface."""

from __future__ import annotations

import json
from pathlib import Path

import typer

from medleakguard import __version__
from medleakguard.benchmark import run_benchmark
from medleakguard.config import AuditConfig
from medleakguard.datasets import (
    build_isic2016_config,
    prepare_isic2016_manifest,
)
from medleakguard.demo import create_demo_dataset, write_demo_config
from medleakguard.pipeline import Auditor

app = typer.Typer(
    name="medleakguard",
    help="Leakage detection, provenance auditing, and safe splitting for medical images.",
    no_args_is_help=True,
    invoke_without_command=True,
)


def _config(path: Path, verbose: bool) -> AuditConfig:
    config = AuditConfig.from_yaml(path)
    if verbose:
        config.runtime.verbose = True
    return config


def _fail(exc: Exception) -> None:
    typer.echo(f"Error: {exc}", err=True)
    raise typer.Exit(code=2) from exc


@app.callback()
def main(
    version: bool = typer.Option(False, "--version", help="Show the package version and exit."),
) -> None:
    """MedLeakGuard research software (not a clinical device)."""

    if version:
        typer.echo(__version__)
        raise typer.Exit()


@app.command()
def validate(
    config: Path = typer.Option(..., "--config", exists=True, dir_okay=False),
    verbose: bool = typer.Option(False, "--verbose"),
) -> None:
    """Validate configuration, manifest, files, decoders, and metadata."""

    try:
        result = Auditor(_config(config, verbose)).validate()
        payload = {
            "samples": len(result.manifest),
            "errors": sum(issue.severity == "error" for issue in result.issues),
            "warnings": sum(issue.severity == "warning" for issue in result.issues),
            "available_checks": result.available_checks,
        }
        typer.echo(json.dumps(payload, indent=2))
        if result.errors:
            raise typer.Exit(code=2)
    except typer.Exit:
        raise
    except Exception as exc:
        _fail(exc)


@app.command()
def ingest(
    config: Path = typer.Option(..., "--config", exists=True, dir_okay=False),
    verbose: bool = typer.Option(False, "--verbose"),
) -> None:
    """Validate and write the canonical privacy-safe manifest."""

    try:
        typer.echo(Auditor(_config(config, verbose)).ingest())
    except Exception as exc:
        _fail(exc)


@app.command()
def fingerprint(
    config: Path = typer.Option(..., "--config", exists=True, dir_okay=False),
    verbose: bool = typer.Option(False, "--verbose"),
) -> None:
    """Compute and cache deterministic file and image fingerprints."""

    try:
        typer.echo(Auditor(_config(config, verbose)).fingerprint())
    except Exception as exc:
        _fail(exc)


def _full_stage(config: Path, verbose: bool, stage: str) -> None:
    try:
        result = Auditor(_config(config, verbose)).run()
        typer.echo(f"{stage} complete: {result.report_path}")
    except Exception as exc:
        _fail(exc)


@app.command()
def audit(
    config: Path = typer.Option(..., "--config", exists=True, dir_okay=False),
    verbose: bool = typer.Option(False, "--verbose"),
) -> None:
    """Run all configured leakage and provenance audits."""

    _full_stage(config, verbose, "Audit")


@app.command()
def split(
    config: Path = typer.Option(..., "--config", exists=True, dir_okay=False),
    verbose: bool = typer.Option(False, "--verbose"),
) -> None:
    """Generate or repair a component-safe split manifest."""

    _full_stage(config, verbose, "Split")


@app.command()
def report(
    config: Path = typer.Option(..., "--config", exists=True, dir_okay=False),
    verbose: bool = typer.Option(False, "--verbose"),
) -> None:
    """Regenerate the audit results and self-contained report."""

    _full_stage(config, verbose, "Report")


@app.command("run")
def run_command(
    config: Path = typer.Option(..., "--config", exists=True, dir_okay=False),
    verbose: bool = typer.Option(False, "--verbose"),
) -> None:
    """Run the complete deterministic pipeline."""

    _full_stage(config, verbose, "Run")


@app.command()
def demo(
    output: Path = typer.Option(Path("outputs/demo"), "--output", file_okay=False),
    seed: int = typer.Option(42, "--seed"),
) -> None:
    """Generate a download-free synthetic dataset and complete audit report."""

    try:
        output = output.expanduser().resolve()
        workspace = output / "synthetic_source"
        manifest, _ = create_demo_dataset(workspace, seed)
        config_path = write_demo_config(workspace, manifest, output, seed)
        result = Auditor(AuditConfig.from_yaml(config_path)).run()
        typer.echo(f"Demo report: {result.report_path}")
    except Exception as exc:
        _fail(exc)


@app.command("prepare-isic2016")
def prepare_isic2016(
    data_root: Path = typer.Option(
        ...,
        "--data-root",
        exists=True,
        file_okay=False,
        help="Directory containing the extracted Kaggle ISIC 2016 archive.",
    ),
    manifest: Path = typer.Option(
        Path("data/isic2016/medleakguard_manifest.csv"),
        "--manifest",
        dir_okay=False,
        help="Private source manifest to create.",
    ),
    allow_partial: bool = typer.Option(
        False,
        "--allow-partial",
        help="Permit a reduced fixture instead of requiring all 1,279 images.",
    ),
) -> None:
    """Prepare the Kaggle ISIC 2016 archive for a configured audit."""

    try:
        prepared = prepare_isic2016_manifest(
            data_root,
            manifest,
            strict_counts=not allow_partial,
        )
        typer.echo(json.dumps(prepared.to_dict(), indent=2))
    except Exception as exc:
        _fail(exc)


@app.command("isic2016")
def isic2016(
    data_root: Path = typer.Option(
        ...,
        "--data-root",
        exists=True,
        file_okay=False,
        help="Directory containing the extracted Kaggle ISIC 2016 archive.",
    ),
    output: Path = typer.Option(
        Path("outputs/isic2016"),
        "--output",
        file_okay=False,
    ),
    seed: int = typer.Option(42, "--seed"),
    allow_partial: bool = typer.Option(
        False,
        "--allow-partial",
        help="Permit a reduced fixture instead of requiring all 1,279 images.",
    ),
) -> None:
    """Prepare and audit a locally downloaded Kaggle ISIC 2016 dataset."""

    try:
        output = output.expanduser().resolve()
        source_manifest = output / ".private" / "isic2016_source_manifest.csv"
        prepared = prepare_isic2016_manifest(
            data_root,
            source_manifest,
            strict_counts=not allow_partial,
        )
        result = Auditor(build_isic2016_config(prepared.manifest_path, output, seed=seed)).run()
        typer.echo(
            f"ISIC 2016 audit complete: {prepared.samples} images; report: {result.report_path}"
        )
    except Exception as exc:
        _fail(exc)


@app.command()
def benchmark(
    config: Path = typer.Option(..., "--config", exists=True, dir_okay=False),
    verbose: bool = typer.Option(False, "--verbose"),
) -> None:
    """Run controlled contamination and scalability benchmarks."""

    try:
        result = run_benchmark(_config(config, verbose))
        typer.echo(f"Benchmark results: {result}")
    except Exception as exc:
        _fail(exc)


if __name__ == "__main__":
    app()
