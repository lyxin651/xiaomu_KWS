#!/usr/bin/env python3
"""实验 A 的单元测试 / 回归测试（pytest）。

运行（服务器，仓库根目录）：
  source .venv/bin/activate
  python -m pytest kws_agc_eval/tests -q

数据不存在时自动 skip，不产生假失败。
"""
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CFG = json.loads((ROOT / 'kws_agc_eval' / 'configs' / 'agc_config.json')
                 .read_text(encoding='utf-8'))
RAW = ROOT / CFG['datasets'][0]['raw_dir']
AGC = ROOT / CFG['agc_root']
BIN = ROOT / 'kws_agc_eval' / 'bin' / 'agc2_cli'

pytestmark = pytest.mark.skipif(not RAW.is_dir(), reason='缺少原始音频')


def ids():
    pat = sorted(RAW.glob('c100-01-*.wav'))[:10]
    return [int(p.stem.split('-')[-1]) for p in pat]


def load(path):
    x, sr = sf.read(str(path), dtype='float32')
    assert sr == 16000
    return x[:, 0] if x.ndim > 1 else x


def test_fixed_gain_matches_scaled_raw():
    """A1 条件必须是严格的 +2 dB 线性增益，长度与原始一致。"""
    g = 10 ** (2.0 / 20.0)
    for sid in ids():
        raw = RAW / f'c100-01-{sid}.wav'
        out = AGC / 'gain_p2' / 'kws_dataset' / f'c100-01-{sid}.wav'
        if not out.exists():
            pytest.skip('尚未生成 gain_p2 音频')
        x, y = load(raw), load(out)
        assert len(x) == len(y)
        assert np.allclose(y, x * g, atol=1e-6)


@pytest.mark.parametrize('cond', ['agc_a2', 'agc_a3', 'agc_a4'])
def test_agc_output_integrity(cond):
    """AGC 输出：等长、有限、无削波失控。"""
    for sid in ids():
        raw = RAW / f'c100-01-{sid}.wav'
        out = AGC / cond / 'kws_dataset' / f'c100-01-{sid}.wav'
        if not out.exists():
            pytest.skip(f'尚未生成 {cond} 音频')
        x, y = load(raw), load(out)
        assert len(x) == len(y), f'{cond} id={sid} 长度不一致'
        assert np.all(np.isfinite(y)), f'{cond} id={sid} 含 NaN/Inf'
        assert np.max(np.abs(y)) <= 1.05, f'{cond} id={sid} 峰值异常 {np.max(np.abs(y))}'


def test_agc_state_reset_per_file():
    """同一 manifest 中两条相同音频必须得到逐位相同的输出（状态复位生效）。"""
    if not BIN.exists():
        pytest.skip('缺少 agc2_cli')
    src = RAW / f'c100-01-{ids()[0]}.wav'
    x = load(src)
    tmp = Path('/tmp/agc_reset_test')
    tmp.mkdir(exist_ok=True)
    (tmp / 'in.f32').write_bytes(x.astype('<f4').tobytes())
    manifest = tmp / 'jobs.tsv'
    manifest.write_text(
        f'{tmp / "in.f32"}\t{tmp / "out1.f32"}\t{tmp / "s1.csv"}\ta\n'
        f'{tmp / "in.f32"}\t{tmp / "out2.f32"}\t{tmp / "s2.csv"}\tb\n',
        encoding='utf-8')
    subprocess.run([str(BIN), '--manifest', str(manifest), '--headroom-db', '8',
                    '--max-gain-db', '6', '--max-gain-change-db-s', '3'],
                   check=True, stdout=subprocess.DEVNULL)
    y1 = np.fromfile(tmp / 'out1.f32', dtype='<f4')
    y2 = np.fromfile(tmp / 'out2.f32', dtype='<f4')
    assert np.array_equal(y1, y2), 'AGC 状态未复位：两条相同输入输出不一致'


def test_agc2_config_really_applied():
    """参数越界应被拒绝：headroom 为负时 CLI 必须报错退出而非静默使用默认值。"""
    if not BIN.exists():
        pytest.skip('缺少 agc2_cli')
    src = RAW / f'c100-01-{ids()[0]}.wav'
    tmp = Path('/tmp/agc_cfg_test')
    tmp.mkdir(exist_ok=True)
    x = load(src)
    (tmp / 'in.f32').write_bytes(x.astype('<f4').tobytes())
    manifest = tmp / 'jobs.tsv'
    manifest.write_text(f'{tmp / "in.f32"}\t{tmp / "o.f32"}\t{tmp / "s.csv"}\ta\n',
                        encoding='utf-8')
    r = subprocess.run([str(BIN), '--manifest', str(manifest),
                        '--headroom-db', '-3'], capture_output=True)
    assert r.returncode != 0, '负 headroom 未被拒绝'


def test_kws_regression_vs_history():
    """回归：raw 条件的判决必须与历史 59,400 次推理的 raw 结果一致。"""
    hist = ROOT / 'kws_enhancer_comparison' / 'results' / 'kws_dataset' / 'sort__raw.csv'
    cur = ROOT / 'kws_agc_eval' / 'results' / 'kws' / 'kws_dataset' / 'sort__raw.csv'
    if not hist.exists() or not cur.exists():
        pytest.skip('缺少历史或本轮 raw 结果')

    def read(p):
        with open(p, newline='', encoding='utf-8') as f:
            return {int(r['sample_id']): r for r in csv.DictReader(f)
                    if r.get('status') == 'ok'}

    h, c = read(hist), read(cur)
    common = sorted(set(h) & set(c))[:50]
    assert common, '没有可比对的公共样本'
    diff = [sid for sid in common
            if int(h[sid]['triggered']) != int(c[sid]['triggered'])]
    assert not diff, f'与历史 raw 结果不一致的样本: {diff}'
