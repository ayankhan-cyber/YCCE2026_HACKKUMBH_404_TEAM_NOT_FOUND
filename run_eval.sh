#!/usr/bin/env bash
# After run_ablations.sh: calibrate threshold (DEV only) + evaluate every run on DEV; stress tests; baselines.
PY=${PY:-.venv/Scripts/python}
mkdir -p logs/eval
for run in main ab_no_polarity ab_raw_gray ab_no_verso_head main_seed7; do
  [ -f checkpoints/$run/best.pt ] || continue
  $PY -m src.evaluate --ckpt checkpoints/$run/best.pt --calibrate
  extra=""; [ "$run" = main ] && extra="--full"
  $PY -m src.evaluate --ckpt checkpoints/$run/best.pt --split dev --out logs/eval/dev_$run.json $extra > /dev/null
done
# inference-time ablations on the main model
$PY -m src.evaluate --split dev --no-flatten  --out logs/eval/dev_main_no_flatten.json > /dev/null
$PY -m src.evaluate --split dev --no-head     --out logs/eval/dev_main_no_verso_head_inference.json > /dev/null
$PY -m src.evaluate --split dev --no-head --no-polarity --out logs/eval/dev_main_no_verso_rejection.json > /dev/null
cp logs/eval/dev_main.json logs/eval_dev.json
$PY -m src.stress --pages 8 --out logs/stress_dev.json
