PY ?= .venv/Scripts/python
audit:
	$(PY) -m src.dataset --audit
test:
	$(PY) -m pytest -q
