#!/usr/bin/env bash
# lr, weight decay and epochs are untuned starting points.
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "Usage: bash scripts/experiments.sh <name>"
  echo "Available: gpu_smoke, effb0_cw_s42, effb0_nocw_s42, dn121_cw_s42, effb0_cw_hflip_s42, effb0_cw_noaug_s42, effb0_cw_s43, effb0_cw_s44"
  exit 1
fi

NAME="$1"
BASE=(python src/training/train.py --epochs 15 --batch-size 32 --lr 3e-4 --weight-decay 1e-4 --patience 5 --num-workers 4)

case "$NAME" in
  gpu_smoke)
    "${BASE[@]}" --run-name gpu_smoke --model efficientnet_b0 --subset 600 --epochs 2 --class-weights
    ;;
  effb0_cw_s42)
    "${BASE[@]}" --run-name effb0_cw_s42 --model efficientnet_b0 --class-weights --seed 42
    ;;
  effb0_nocw_s42)
    "${BASE[@]}" --run-name effb0_nocw_s42 --model efficientnet_b0 --seed 42
    ;;
  dn121_cw_s42)
    "${BASE[@]}" --run-name dn121_cw_s42 --model densenet121 --class-weights --seed 42
    ;;
  effb0_cw_hflip_s42)
    "${BASE[@]}" --run-name effb0_cw_hflip_s42 --model efficientnet_b0 --class-weights --hflip --seed 42
    ;;
  effb0_cw_noaug_s42)
    "${BASE[@]}" --run-name effb0_cw_noaug_s42 --model efficientnet_b0 --class-weights --no-aug --seed 42
    ;;
  effb0_cw_s43)
    "${BASE[@]}" --run-name effb0_cw_s43 --model efficientnet_b0 --class-weights --seed 43
    ;;
  effb0_cw_s44)
    "${BASE[@]}" --run-name effb0_cw_s44 --model efficientnet_b0 --class-weights --seed 44
    ;;
  *)
    echo "Unknown experiment: $NAME"
    echo "Usage: bash scripts/experiments.sh <name>"
    echo "Available: gpu_smoke, effb0_cw_s42, effb0_nocw_s42, dn121_cw_s42, effb0_cw_hflip_s42, effb0_cw_noaug_s42, effb0_cw_s43, effb0_cw_s44"
    exit 1
    ;;
esac
