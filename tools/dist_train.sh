#!/usr/bin/env bash
set -e
set -x

# TRAIN.BATCH_SIZE is per GPU, and the paper trains with batch 8 on one GPU (supp. Sec. 2.2). tools/train.py
# stops unless GPUS x BATCH_SIZE x ACCUM_STEPS equals the config's TRAIN.TOTAL_BATCH_SIZE, e.g.
#   GPUS=2 bash tools/dist_train.sh configs/transcues/trans10kv2_b1.yaml TRAIN.BATCH_SIZE 4
CONFIG=$1
GPUS=${GPUS:-1}

python -m torch.distributed.run --standalone --nproc_per_node="$GPUS" \
  "$(dirname "$0")/train.py" --config-file "$CONFIG" "${@:2}"
