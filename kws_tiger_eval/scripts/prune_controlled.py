#!/usr/bin/env python3
"""删除受控集中指定类别（默认 wake_noise）的旧分离 WAV 与结果行，便于重跑。"""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
KINDS = set(sys.argv[1:] or ['wake_noise'])

# 1) 分离 WAV
for model in ('tiger_small', 'tiger_tiny'):
    d = ROOT / 'data' / 'tiger_separated' / model / 'tiger_controlled'
    n = 0
    for p in list(d.glob('*.wav')):
        if any(p.name.startswith(k + '_') for k in KINDS):
            p.unlink()
            n += 1
    print(f'[wav] {model}: 删除 {n}')

# 2) 分离元信息 CSV（按 clip_id 前缀）
for p in (ROOT / 'kws_tiger_eval' / 'results' / 'separation').glob('*__tiger_controlled.csv'):
    with open(p, newline='', encoding='utf-8') as f:
        rd = csv.DictReader(f)
        fields, rows = rd.fieldnames, list(rd)
    keep = [r for r in rows if not any(r['stem'].startswith(k + '_') for k in KINDS)]
    with open(p, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(keep)
    print(f'[sep] {p.name}: {len(rows)} -> {len(keep)}')

# 3) KWS 结果 CSV（按 clip_id 前缀）
for p in (ROOT / 'kws_tiger_eval' / 'results' / 'kws_controlled').glob('*.csv'):
    with open(p, newline='', encoding='utf-8') as f:
        rd = csv.DictReader(f)
        fields, rows = rd.fieldnames, list(rd)
    keep = [r for r in rows if not any(r['clip_id'].startswith(k + '_') for k in KINDS)]
    with open(p, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(keep)
    print(f'[kws] {p.name}: {len(rows)} -> {len(keep)}')
