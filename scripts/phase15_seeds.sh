#!/bin/zsh
# Multi-seed confirmation: seeds 1-2 for the four adopted T1 streaming
# variants, trained sequentially then stream-evaluated at the adopted
# windows. Run from repo root: zsh scripts/phase15_seeds.sh
set -e
PY="PYTHONPATH=src .venv/bin/python"

for S in 1 2; do
  # InHARD T1 skeleton (fast, early signal)
  eval "$PY -m har.train --data data/processed_xsubject_t1 \
    --out outputs/phase15/inhard_t1_skel_s$S --epochs 60 --seed $S"
  eval "$PY -m har.stream_eval --data data/processed_xsubject_t1 \
    --run outputs/phase15/inhard_t1_skel_s$S --window 60 \
    --thresholds 0.0 0.3 0.5 0.7 0.9 --out outputs/phase15/t1_inhard_base_s$S"

  # InHARD T1-fusion
  eval "$PY -m har.train --data data/processed_xsubject_t1 \
    --out outputs/phase15/inhard_t1_fusion_s$S --epochs 60 --seed $S \
    --rgb-features data/processed_xsubject_t1/rgb_dinov2.npz"
  eval "$PY -m har.stream_eval --data data/processed_xsubject_t1 \
    --run outputs/phase15/inhard_t1_fusion_s$S --window 60 --rgb-oracle \
    --oracle-data data/processed_xsubject \
    --oracle-features data/processed_xsubject/rgb_dinov2.npz \
    --thresholds 0.0 0.3 0.5 0.7 0.9 --out outputs/phase15/t1fusion_inhard_s$S"

  # IKEA T1 skeleton
  eval "$PY -m har.train --data data/ikea_asm/processed_t1 \
    --out outputs/phase15/ikea_t1_skel_s3_s$S --epochs 90 --lr 0.1 \
    --weight-decay 5e-4 --warmup-epochs 5 --seed $S \
    --skeleton-streams joint,bone,vel --stream-format 2dconf"
  eval "$PY -m har.stream_eval --dataset ikea --data data/ikea_asm/processed_t1 \
    --run outputs/phase15/ikea_t1_skel_s3_s$S \
    --thresholds 0.0 0.3 0.5 0.7 0.9 --out outputs/phase15/t1_ikea_base_s$S"

  # IKEA T1-fusion
  eval "$PY -m har.train --data data/ikea_asm/processed_t1 \
    --out outputs/phase15/ikea_t1_fusion_s$S --epochs 90 --lr 0.1 \
    --weight-decay 5e-4 --warmup-epochs 5 --seed $S \
    --skeleton-streams joint,bone,vel --stream-format 2dconf \
    --rgb-features data/ikea_asm/processed_t1/rgb_dinov3.npz"
  eval "$PY -m har.stream_eval --dataset ikea --data data/ikea_asm/processed_t1 \
    --run outputs/phase15/ikea_t1_fusion_s$S --rgb-oracle \
    --oracle-data data/ikea_asm/processed \
    --oracle-features data/ikea_asm/processed/rgb_dinov3.npz \
    --thresholds 0.0 0.3 0.5 0.7 0.9 --out outputs/phase15/t1fusion_ikea_s$S"
done
echo "SEEDS DONE"
