#!/usr/bin/env bash
# 实验 B 全流程（在仓库根目录执行）。可重复运行，已完成的步骤自动跳过。
#
#   bash kws_tiger_eval/scripts/run_all.sh [PYTHON] [NSHARDS]
#
# 依赖：kws_tiger_eval/scripts/env_setup.sh 已跑过（venv + 权重）。
set -euo pipefail

PY="${1:-$HOME/venvs/tiger/bin/python}"
N="${2:-12}"
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
cd "$ROOT"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCH_THREADS=1

echo "==> 1/7 Smoke test"
"$PY" kws_tiger_eval/scripts/smoke_test.py --models tiger_small tiger_tiny

echo "==> 2/7 TIGER 分离（small + tiny，分片）"
for M in tiger_small tiger_tiny; do
  for K in $(seq 0 $((N - 1))); do
    "$PY" kws_tiger_eval/scripts/separate_dataset.py --models "$M" \
        --shard "$K" --nshards "$N" \
        >> "kws_tiger_eval/results/sep_${M}_$K.log" 2>&1 &
  done
  wait
  "$PY" kws_tiger_eval/scripts/separate_dataset.py --models "$M" --merge
done

echo "==> 3/7 Raw 条件 KWS（分片）"
for K in $(seq 0 $((N - 1))); do
  "$PY" kws_tiger_eval/scripts/run_dual_kws.py --conditions raw \
      --shard "$K" --nshards "$N" >> "kws_tiger_eval/results/raw_$K.log" 2>&1 &
done
wait
"$PY" kws_tiger_eval/scripts/run_dual_kws.py --conditions raw --merge

echo "==> 4/7 双路 KWS + OR 融合（分片）"
for K in $(seq 0 $((N - 1))); do
  "$PY" kws_tiger_eval/scripts/run_dual_kws.py --conditions tiger_small tiger_tiny \
      --shard "$K" --nshards "$N" >> "kws_tiger_eval/results/dual_$K.log" 2>&1 &
done
wait
"$PY" kws_tiger_eval/scripts/run_dual_kws.py --conditions tiger_small tiger_tiny --merge

echo "==> 5/7 受控双说话人 / 噪声诊断集（120 条）"
"$PY" kws_tiger_eval/scripts/make_controlled_set.py
"$PY" kws_tiger_eval/scripts/run_controlled.py

echo "==> 6/7 分析与图表"
"$PY" kws_tiger_eval/scripts/analyze_tiger.py

echo "==> 7/7 报告"
"$PY" kws_tiger_eval/scripts/make_report.py
