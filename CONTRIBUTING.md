# Contributing

Contributions are welcome through issues and pull requests. Do not submit patient data,
credentials, private identifiers, or outputs containing them.

1. Create a Python 3.10+ environment and run `python -m pip install -e ".[dev]"`.
2. Run `pre-commit install`.
3. Add tests for changed behavior.
4. Run `ruff check .`, `ruff format --check .`, `mypy src/medleakguard`, and `pytest`.
5. Document threshold, schema, output, and compatibility changes.

Use deterministic fixtures and preserve upstream dataset licenses. New detectors must record
their version, evidence, thresholds, hard/soft policy, and failure behavior.

