#!/usr/bin/env bash
# DSBI-focused training: DSBI pages sampled 3x more often than Angelina photos
PY=${PY:-.venv/Scripts/python}
$PY -m src.train --seed 42 --run dsbi_focus --no-verso-head --dsbi-weight 3.0 --epochs ${EP:-30} --workers 3
