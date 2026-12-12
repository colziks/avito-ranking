#!/usr/bin/env bash
# Обучение 13 моделей с проверкой по дням и прогноз на тест. Для нейросетей нужна видеокарта с CUDA.
set -euo pipefail
cd "$(dirname "$0")/work"
PY="${PYTHON:-python}"

gbdt() {
  "$PY" ../src/gbdt.py "$@" --test
}

nn() {
  "$PY" ../src/nn.py "$@" --test
}

# Бустинг
gbdt gbdt_full --worlds full --obj binary
gbdt gbdt_full_contact --worlds full --obj binary --seed 2 --w3 5
gbdt gbdt_cut_rank --worlds cut0,cut1 --obj rank_xendcg
gbdt gbdt_cut_rank_small --worlds cut0,cut1 --obj rank_xendcg --ff 0.25 --leaves 23 --seed 4
gbdt gbdt_cut --worlds cut0,cut1 --obj binary --lr 0.05 --seed 3 --sw 0.5

# Бустинг с поправкой на смену pctr
gbdt gbdt_full_regime --worlds full_regime --obj binary
gbdt gbdt_cut_regime --worlds cut0_regime,cut1_regime --obj binary --lr 0.05 --seed 3 --sw 0.5

# Нейросети
nn nn_full_2 --world full_regime --seed 2
nn nn_full_4 --world full_regime --seed 4
nn nn_full_5 --world full_regime --seed 5
nn nn_cut_1 --world cut0_regime --aug cut1_regime --seed 1
nn nn_cut_3 --world cut0_regime --aug cut1_regime --seed 3
nn nn_cut_6 --world cut0_regime --aug cut1_regime --seed 6
