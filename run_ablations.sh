#!/usr/bin/env bash
# Sequential training queue (one run at a time: Windows paging file is the limit, not the GPU).
PY=${PY:-.venv/Scripts/python}
EP=${EP:-20}
$PY -m src.train --seed 42 --run main --epochs $EP --workers 3
$PY -m src.evaluate --calibrate
$PY -m src.train --seed 42 --run ab_no_polarity --no-polarity --epochs $EP --workers 3
$PY -m src.train --seed 42 --run ab_raw_gray --no-micro-shadow --epochs $EP --workers 3
$PY -m src.train --seed 42 --run ab_no_verso_head --no-verso-head --epochs $EP --workers 3
$PY -m src.train --seed 7 --run main_seed7 --epochs $EP --workers 3
