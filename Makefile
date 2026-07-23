# SPDX-License-Identifier: Apache-2.0
.PHONY: install lint typecheck test build demo reproduce-quick

install:
	python -m pip install -e ".[dev]"

lint:
	ruff check .
	ruff format --check .

typecheck:
	mypy src/medleakguard

test:
	pytest

build:
	python -m build

demo:
	medleakguard demo --output outputs/demo

reproduce-quick:
	bash scripts/reproduce_quick.sh

