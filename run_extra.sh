#!/usr/bin/env bash
# second seed of the no-verso-head model (variance check for the dev-selected final model).
# Start it only after run_ablations.sh has finished (sequential: Windows paging file limits concurrent runs).
PY=${PY:-.venv/Scripts/python}
$PY -m src.train --seed 7 --run ab_no_verso_head_seed7 --no-verso-head --epochs ${EP:-20} --workers 3
