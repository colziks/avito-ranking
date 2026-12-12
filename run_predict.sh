#!/usr/bin/env bash
# Смесь моделей: subs/final.csv и subs/final-top10.txt
set -euo pipefail
cd "$(dirname "$0")/work"
PY="${PYTHON:-python}"

models=(
  gbdt_full.npy:0.7
  gbdt_full_contact.npy:0.3
  gbdt_cut_rank.npy:0.25
  gbdt_cut_rank_small.npy:0.25
  gbdt_cut.npy:0.5
  gbdt_full_regime.npy:1
  gbdt_cut_regime.npy:1
  nn_full_2.npy:0.6667
  nn_full_4.npy:0.6667
  nn_full_5.npy:0.6667
  nn_cut_1.npy:0.6667
  nn_cut_3.npy:0.6667
  nn_cut_6.npy:0.6667
)
"$PY" ../src/submit.py final "${models[@]}"
