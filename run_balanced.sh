#!/usr/bin/env bash
# Balanced retrain: DSBI weight 1.0 (equal to Angelina), same recipe as dsbi_focus.
PY=${PY:-.venv/Scripts/python}
export PYTHONIOENCODING=utf-8
$PY -m src.train --seed 42 --run balanced --no-verso-head --dsbi-weight 1.0 --epochs ${EP:-30} --workers 3
