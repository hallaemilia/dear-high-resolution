#!/usr/bin/env bash
# End-to-end smoke walkthrough: synthetic data -> one training step -> evaluate.
# Real Pendulum data will train a meaningful model; this script only proves
# the pipeline runs, using data/checkpoints written into a temp directory.
set -euo pipefail

WORKDIR="$(mktemp -d)"
trap 'rm -rf "$WORKDIR"' EXIT

echo "Generating synthetic data in $WORKDIR/data ..."
python examples/generate_synthetic_pendulum.py --output-dir "$WORKDIR/data" --n 8

echo "Training one tiny step ..."
python -m dear_highres.train \
  --dataset pendulum --labels pend --sup_type l2 \
  --data_dir "$WORKDIR/data" --image_size 64 \
  --latent_dim 6 --enc_arch resnet18 --enc_fc_size 32 \
  --g_conv_dim 8 --d_conv_dim 8 --dis_fc_size 32 \
  --batch_size 2 --num_workers 0 --n_epochs 1 --max-batches-per-epoch 1 \
  --sample_every_epoch 0 --save_model_every 1 \
  --output-dir "$WORKDIR/run"

echo "Evaluating the resulting checkpoint ..."
python -m dear_highres.evaluate \
  --checkpoint "$WORKDIR/run/model1.sav" \
  --output-dir "$WORKDIR/eval" \
  --n-samples 4

echo "Done. Generated images are in $WORKDIR/eval (removed on exit)."
