#!/usr/bin/env bash
# TIGER 复现环境（CPU 版 torch；如需 GPU 把 index-url 换成 cu121 对应的 wheel）
# 用法：bash kws_tiger_eval/scripts/env_setup.sh [venv_path]
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
VENV="${1:-$HOME/venvs/tiger}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

if [ ! -d "$VENV" ]; then
  python3 -m venv "$VENV"
  "$VENV/bin/pip" install -q --upgrade pip
fi

"$VENV/bin/pip" install -q torch==2.4.1 torchaudio==2.4.1 \
    --index-url https://download.pytorch.org/whl/cpu
"$VENV/bin/pip" install -q "huggingface_hub==0.26.2" pyyaml einops "numpy<2" \
    soundfile torch_complex "typeguard<3" rich pytorch-lightning safetensors \
    librosa onnxruntime==1.19.2 matplotlib pandas pytest

# TIGER 源码（只读引用，不入库）
if [ ! -d "$ROOT/third_party/TIGER" ]; then
  mkdir -p "$ROOT/third_party"
  git clone --depth 1 https://github.com/JusperLee/TIGER.git \
      "$ROOT/third_party/TIGER"
fi
echo "==> TIGER 源码: $(git -C "$ROOT/third_party/TIGER" log --oneline -1)"

# 预下载权重（镜像）
"$VENV/bin/python" - <<'PY'
import os, sys
from huggingface_hub import snapshot_download
cache = os.path.join(os.getcwd(), 'models', 'tiger_cache')
for repo in ('JusperLee/TIGER-speech-small', 'JusperLee/TIGER-speech-tiny'):
    p = snapshot_download(repo, cache_dir=cache)
    print(f'{repo} -> {p}')
PY
echo "==> 环境就绪: $VENV"
