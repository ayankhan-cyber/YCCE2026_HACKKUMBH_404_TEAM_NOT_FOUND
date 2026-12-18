#!/usr/bin/env bash
# After run_ablations.sh: calibrate threshold (DEV only) + evaluate every run on DEV; stress tests; baselines.
PY=${PY:-.venv/Scripts/python}
mkdir -p logs/eval
FINAL=$(cat checkpoints/FINAL)
for run in $FINAL main ab_no_polarity ab_raw_gray main_seed7 ab_no_verso_head_seed7; do
  [ -f checkpoints/$run/best.pt ] || continue
  [ -f logs/eval/dev_$run.json ] && [ "$FORCE" != 1 ] && continue   # idempotent
  $PY -m src.evaluate --ckpt checkpoints/$run/best.pt --calibrate
  extra=""; [ "$run" = "$FINAL" ] && extra="--full"
  $PY -m src.evaluate --ckpt checkpoints/$run/best.pt --split dev --out logs/eval/dev_$run.json $extra > /dev/null
done
# inference-time ablations on the final model
$PY -m src.evaluate --split dev --no-flatten --out logs/eval/dev_final_no_flatten.json > /dev/null
$PY -m src.evaluate --split dev --no-polarity --out logs/eval/dev_final_no_polarity_cue.json > /dev/null
cp logs/eval/dev_$FINAL.json logs/eval_dev.json
$PY -m src.stress --pages 8 --out logs/stress_dev.json
