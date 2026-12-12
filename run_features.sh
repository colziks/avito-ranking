#!/usr/bin/env bash
# Признаки: около 5 минут, до 14 ГБ памяти
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p work subs
cd work
PY="${PYTHON:-python}"

"$PY" ../src/prepare.py
"$PY" ../src/feat_static.py
"$PY" ../src/sessions.py
"$PY" ../src/feat_world.py 0 static2.parquet feat_full.parquet

# История покупателя обрезается так же, как в тесте
"$PY" ../src/feat_trunc.py feat_full.parquet feat_cut0.parquet 0
"$PY" ../src/feat_trunc.py feat_full.parquet feat_cut1.parquet 1

# Поправка на смену модели pctr
for name in full cut0 cut1; do
  "$PY" ../src/feat_regime.py "feat_$name.parquet" "feat_${name}_regime.parquet"
done
