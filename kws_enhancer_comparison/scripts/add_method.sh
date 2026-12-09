#!/usr/bin/env bash
# 新增一种增强算法并评测：三模型 × 两数据集 × 全部条件
#
# 用法（在服务器 /home/leiyuxin/code/gongniu 下）：
#   bash scripts/add_method.sh <方法显示名> <增强音频根目录>
# 例：
#   bash scripts/add_method.sh SingleChannel-SE /home/guoxin/kws_SE/se_outputs/single_channel_se
#
# 约定源目录结构：
#   <根目录>/kws_dataset/audio/*.wav   392 条（c100-01-<id>.wav）
#   <根目录>/audio/*.wav               928 条（c100-01-<id>_raw.wav）
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1

NAME="${1:?需要方法显示名，如 SingleChannel-SE}"
SRC="${2:?需要增强音频根目录}"

mkdir -p "data/enhanced/$NAME"
ln -sfn "$SRC/kws_dataset/audio" "data/enhanced/$NAME/kws_dataset"
ln -sfn "$SRC/audio" "data/enhanced/$NAME/kws_dataset_1016_5"

n1=$(ls "data/enhanced/$NAME/kws_dataset"/*.wav 2>/dev/null | wc -l)
n2=$(ls "data/enhanced/$NAME/kws_dataset_1016_5"/*.wav 2>/dev/null | wc -l)
echo "== $NAME: kws_dataset=$n1 条, kws_dataset_1016_5=$n2 条"
if [ "$n1" -ne 392 ] || [ "$n2" -ne 928 ]; then
  echo "!! 数量不符（期望 392 / 928），已停止"; exit 1
fi

python3 - "$NAME" <<'PY'
import json, sys
name = sys.argv[1]
cfg = json.load(open('config.json', encoding='utf-8'))
if name not in cfg['methods']:
    cfg['methods'].append(name)
    json.dump(cfg, open('config.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
    print(f'config.json: 已加入 {name}')
else:
    print(f'config.json: {name} 已存在')
print('模型:', cfg['models'])
PY

# 三模型 × 两数据集 并行（每路 392 或 928 条）
i=0
for ds in kws_dataset kws_dataset_1016_5; do
  for m in $(python3 -c "import json;print(' '.join(json.load(open('config.json'))['models']))"); do
    i=$((i + 1))
    ORT_THREADS=4 nohup .venv/bin/python scripts/run_limited.py \
      --datasets "$ds" --models "$m" --methods "$NAME" \
      > "add_${NAME//[^A-Za-z0-9]/_}_${ds}_${m}.log" 2>&1 &
  done
done
wait
echo "[run done] $(date '+%F %T')"

python3 /tmp/dedupe_results.py | tail -3
.venv/bin/python scripts/analyze_results.py
echo "[all done] $(date '+%F %T')"
