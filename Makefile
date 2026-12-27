.PHONY: test lint check-config audit-release clean

PYTHON ?= python3

test:
	PYTHONPATH=src $(PYTHON) -m pytest tests/ -v

lint:
	ruff check src/ tests/

check-config:
	PYTHONPATH=src $(PYTHON) -m sudo_safeguard.cli check-config --policy policy.example.json

audit-release:
	$(PYTHON) scripts/audit_release.py

clean:
	rm -rf .pytest_cache build dist src/*.egg-info
	find src tests -name '__pycache__' -type d -exec rm -rf {} +
