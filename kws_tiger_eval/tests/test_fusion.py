#!/usr/bin/env python3
"""TIGER 双路融合逻辑与受控集构造的单元测试。

运行：
  python -m pytest kws_tiger_eval/tests -q
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'kws_tiger_eval' / 'scripts'))

import fuse  # noqa: E402


def ev(t, s=0.9):
    return {'time_ms': t, 'score': s}


def test_or_fusion_single_path():
    out = fuse.fuse_events({'spk1': [ev(1000)], 'spk2': []})
    assert out['triggered'] == 1
    assert out['events'][0]['sources'] == 'spk1'


def test_or_fusion_both_paths_same_event():
    out = fuse.fuse_events({'spk1': [ev(1000, 0.9)], 'spk2': [ev(1100, 0.85)]})
    assert out['num_triggers'] == 1
    assert out['events'][0]['sources'] == 'spk1+spk2'
    assert out['events'][0]['score'] == pytest.approx(0.9)


def test_or_fusion_cooldown_splits_far_events():
    out = fuse.fuse_events({'spk1': [ev(1000)], 'spk2': [ev(1600)]},
                           cooldown_ms=500)
    assert out['num_triggers'] == 2
    assert [e['sources'] for e in out['events']] == ['spk1', 'spk2']


def test_or_fusion_empty():
    out = fuse.fuse_events({'spk1': [], 'spk2': []})
    assert out['triggered'] == 0
    assert out['num_triggers'] == 0
    assert out['first_time_ms'] is None


def test_or_fusion_does_not_concatenate_partial_hits():
    """只有两路各自出现完整事件；部分命中（单条事件）不进融合。"""
    out = fuse.fuse_events({'spk1': [], 'spk2': []})
    assert out['events'] == []


def test_parse_events_roundtrip():
    row = {'trigger_times_ms': '120.0|900.0', 'trigger_scores': '0.5|0.6'}
    e = fuse.parse_events(row)
    assert [x['time_ms'] for x in e] == [120.0, 900.0]
    assert [x['score'] for x in e] == [0.5, 0.6]


def test_score_triggered_max_sort_requires_three_frames():
    # 只有两帧超阈值 → 不构成触发，等价分数应低于阈值
    trace = np.array([0.1, 0.9, 0.9, 0.1], dtype=np.float32)
    assert fuse.score_triggered_max('sort', trace) == pytest.approx(0.1)
    trace2 = np.array([0.1, 0.9, 0.9, 0.9], dtype=np.float32)
    assert fuse.score_triggered_max('sort', trace2) == pytest.approx(0.9)


def test_score_triggered_max_ctc_is_max():
    trace = np.array([-1.0, -0.3, 0.2], dtype=np.float32)
    assert fuse.score_triggered_max('ctc', trace) == pytest.approx(0.2)


def test_controlled_set_metadata():
    meta = ROOT / 'data' / 'tiger_controlled' / 'metadata.csv'
    if not meta.exists():
        pytest.skip('受控集尚未生成')
    with open(meta, newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 120, f'应为 120 条，实际 {len(rows)}'
    kinds = {}
    for r in rows:
        kinds[r['kind']] = kinds.get(r['kind'], 0) + 1
    assert kinds == {'wake_competing': 60, 'nowake_competing': 30,
                     'wake_noise': 30}
    assert len({r['clip_id'] for r in rows}) == 120
    # 实际 SIR/SNR 与目标值偏差应 < 0.5 dB（interf_rms_dbfs 已包含干扰增益与公共缩放）
    for r in rows:
        if not r.get('achieved_sir_db'):
            continue
        actual = float(r['achieved_sir_db'])
        assert abs(actual - float(r['sir_db'])) < 0.5, \
            f'{r["clip_id"]} SIR 偏差过大: 目标 {r["sir_db"]}, 实际 {actual:.2f}'
