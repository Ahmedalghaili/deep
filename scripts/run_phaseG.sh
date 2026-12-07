#!/bin/bash
# Phase G pipeline: preprocess -> stage 1 (external pretrain) -> stage 2 (IDRiD fine-tune)
# External data: APTOS 2019 (Indian patients, ICDR 0-4) and Messidor-2 (high-quality, adjudicated grades).
# Expects APTOS (train.csv + train_images/) in ../external_data/aptos_full and Messidor-2 parquet in ../external_data/messidor2/data.
cd "$(dirname "$0")/.."
.venv/bin/python -W ignore scripts/prep_external.py aptos messidor2 || exit 1
echo "=== prep done $(date +%T)"
bash scripts/run_queue.sh configs/queues/G1_ext_pretrain.txt
echo "=== stage 1 done $(date +%T)"
bash scripts/run_queue.sh configs/queues/G2_idrid_finetune.txt
echo "=== stage 2 done $(date +%T)"
