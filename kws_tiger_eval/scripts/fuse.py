#!/usr/bin/env python3
"""双路检测事件的事件级 OR 融合（纯函数，便于单元测试）。

规则：
  * 两路各自保持原有判决逻辑（SORT 连续 3 帧 / CTC 路径分数 + 500 ms 冷却）；
  * OR 融合只看“是否出现完整唤醒事件”，不拼接两路的部分关键词结果，
    也不按能量挑选单路；
  * 融合后按时间排序，若相邻事件间隔 < cooldown_ms，视为同一次唤醒，
    保留最早一条并记录命中的路（spk1 / spk2 / both）。
"""
import numpy as np


def fuse_events(path_events, cooldown_ms=500.0):
    """path_events: {'spk1': [{'time_ms':..., 'score':...}, ...], 'spk2': [...]}

    返回 {'events': [...], 'triggered': 0/1, 'num_triggers': n,
          'first_time_ms': float|None}
    """
    merged = []
    for name in ('spk1', 'spk2'):
        for e in path_events.get(name, []) or []:
            merged.append({'time_ms': float(e['time_ms']), 'score': float(e['score']),
                           'path': name})
    merged.sort(key=lambda e: (e['time_ms'], e['path']))

    kept = []
    for e in merged:
        if kept and (e['time_ms'] - kept[-1]['time_ms']) < cooldown_ms:
            last = kept[-1]
            last['sources'].add(e['path'])
            last['scores'].append(e['score'])
            continue
        kept.append({'time_ms': e['time_ms'], 'score': e['score'],
                     'sources': {e['path']}, 'scores': [e['score']]})

    out = []
    for k in kept:
        out.append({'time_ms': k['time_ms'],
                    'score': float(max(k['scores'])),
                    'sources': '+'.join(sorted(k['sources']))})
    return {'events': out,
            'triggered': int(len(out) > 0),
            'num_triggers': len(out),
            'first_time_ms': out[0]['time_ms'] if out else None}


def parse_events(row):
    """把结果 CSV 中的 trigger_times_ms/trigger_scores 字段解析成事件列表。"""
    times = [x for x in (row.get('trigger_times_ms') or '').split('|') if x]
    scores = [x for x in (row.get('trigger_scores') or '').split('|') if x]
    events = []
    for t, s in zip(times, scores):
        try:
            events.append({'time_ms': float(t), 'score': float(s)})
        except ValueError:
            continue
    return events


def fuse_rows(row1, row2, cooldown_ms=500.0):
    """两条路径的 CSV 行 → 融合结果字段。"""
    return fuse_events({'spk1': parse_events(row1), 'spk2': parse_events(row2)},
                       cooldown_ms=cooldown_ms)


def score_triggered_max(model, trace):
    """由逐帧分数曲线判断“该样本在阈值 t 下是否触发”的等价判决分数。

    SORT：连续 3 帧 ≥ thr ⇔ 3 帧滑窗最小值 ≥ thr；
    CTC：路径分数 ≥ thr（触发后 matcher 复位只会重新累积，不影响是否触发）。
    """
    if trace is None or len(trace) == 0:
        return -np.inf
    if model == 'sort':
        if len(trace) < 3:
            return -np.inf
        w = np.min(np.lib.stride_tricks.sliding_window_view(
            np.asarray(trace), 3), axis=1)
        return float(np.max(w))
    return float(np.max(trace))
