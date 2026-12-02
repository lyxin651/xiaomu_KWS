#!/usr/bin/env bash
# 构建 WebRTC AGC2 离线 CLI。
#
# 思路：把 agc2_cli.cpp 放进 webrtc-audio-processing 的 examples/ 下，
# 复用它已有的 meson 依赖（audio_processing_dep + absl_dep），避免手工拼
# 静态库依赖；构建产物拷回 kws_agc_eval/bin/agc2_cli。
#
# 用法：
#   bash kws_agc_eval/scripts/build_agc2.sh
# 可覆盖：
#   APM_SRC=~/third_party/webrtc-audio-processing  APM_PREFIX=~/third_party/apm-install
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
APM_SRC="${APM_SRC:-$HOME/third_party/webrtc-audio-processing}"
APM_PREFIX="${APM_PREFIX:-$HOME/third_party/apm-install}"
JOBS="${JOBS:-24}"

if [ ! -d "$APM_SRC" ]; then
  mkdir -p "$(dirname "$APM_SRC")"
  git clone --depth 1 https://gitlab.freedesktop.org/pulseaudio/webrtc-audio-processing.git "$APM_SRC"
fi

echo "==> AGC2 源码版本: $(git -C "$APM_SRC" log --oneline -1)"

cp "$HERE/agc2_cli.cpp" "$APM_SRC/examples/agc2_cli.cpp"
if ! grep -q "agc2_cli" "$APM_SRC/examples/meson.build"; then
  # 幂等追加构建目标；include 路径与 run-offline 保持一致
  cat >> "$APM_SRC/examples/meson.build" <<'EOF'

executable('agc2_cli',
  'agc2_cli.cpp',
  install: false,
  include_directories: top_incdir,
  dependencies: [audio_processing_dep, absl_dep]
)
EOF
fi

if [ ! -d "$APM_SRC/build" ]; then
  python3 -m pip install --user --quiet meson
  "$HOME/.local/bin/meson" setup "$APM_SRC/build" --buildtype=release \
      -Ddefault_library=static --prefix="$APM_PREFIX"
fi

ninja -C "$APM_SRC/build" -j "$JOBS" examples/agc2_cli

mkdir -p "$ROOT/kws_agc_eval/bin"
cp "$APM_SRC/build/examples/agc2_cli" "$ROOT/kws_agc_eval/bin/agc2_cli"
chmod +x "$ROOT/kws_agc_eval/bin/agc2_cli"
echo "==> 构建完成: $ROOT/kws_agc_eval/bin/agc2_cli"
"$ROOT/kws_agc_eval/bin/agc2_cli" --help 2>&1 | head -5 || true
