PY ?= .venv/Scripts/python

audit:
	$(PY) -m src.dataset --audit
test:
	$(PY) -m pytest -q
train:
	./run_ablations.sh
eval:
	./run_eval.sh
app:
	$(PY) run_app.py
report:
	$(PY) -m src.report
