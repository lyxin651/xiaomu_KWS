#!/usr/bin/env bash
# 实验 A 全流程（在仓库根目录执行）。可重复运行，已完成的步骤自动跳过。
#
#   bash kws_agc_eval/scripts/run_all.sh [PYTHON] [NSHARDS] [PROCS]
#
# 默认：PYTHON=python3  NSHARDS=16  PROCS=12
set -euo pipefail

PY="${1:-python3}"
N="${2:-16}"
P="${3:-12}"
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
cd "$ROOT"

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

echo "==> 1/5 构建 AGC2 CLI"
bash kws_agc_eval/scripts/build_agc2.sh

echo "==> 2/5 生成条件音频（AGC + 固定增益）"
"$PY" kws_agc_eval/scripts/process_agc.py --procs "$P"

echo "==> 3/5 KWS 批量评测（分片并行）"
for K in $(seq 0 $((N - 1))); do
  "$PY" kws_agc_eval/scripts/run_kws_eval.py --shard "$K" --nshards "$N" \
      >> "kws_agc_eval/results/run_shard_$K.log" 2>&1 &
done
wait
"$PY" kws_agc_eval/scripts/run_kws_eval.py --merge

echo "==> 4/5 分析 + 图表"
"$PY" kws_agc_eval/scripts/analyze_agc.py

echo "==> 5/5 报告"
"$PY" kws_agc_eval/scripts/make_report.py
