#!/usr/bin/env python3
"""修复受控集分离元信息 CSV 的列错位。

run_controlled.py 早期版本按 `meta.keys()` 顺序写值（stem/数值.../sample_id/
dataset/model_key），而文件表头是 (stem, sample_id, dataset, model_key, 数值...)，
导致所有行旋转错位。这里按“值顺序”重排并去重。
"""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / 'kws_tiger_eval' / 'results' / 'separation'

VAL_ORDER = ['stem', 'n_samples_in', 'n_samples_out', 'length_match', 'num_sources',
             'latency_ms', 'rtf', 'rms_in_dbfs', 'peak_in_dbfs', 'spk1_rms_dbfs',
             'spk1_peak_dbfs', 'spk1_clip_ratio', 'spk2_rms_dbfs', 'spk2_peak_dbfs',
             'spk2_clip_ratio', 'recon_err_db', 'sample_id', 'dataset', 'model_key']
OUT_ORDER = ['stem', 'sample_id', 'dataset', 'model_key', 'n_samples_in',
             'n_samples_out', 'length_match', 'num_sources', 'latency_ms', 'rtf',
             'rms_in_dbfs', 'peak_in_dbfs', 'spk1_rms_dbfs', 'spk1_peak_dbfs',
             'spk1_clip_ratio', 'spk2_rms_dbfs', 'spk2_peak_dbfs',
             'spk2_clip_ratio', 'recon_err_db']


def main():
    for model in ('tiger_small', 'tiger_tiny'):
        p = RES / f'{model}__tiger_controlled.csv'
        rows, seen = [], {}
        with open(p, newline='', encoding='utf-8') as f:
            rd = csv.reader(f)
            next(rd, None)
            for vals in rd:
                if len(vals) != len(VAL_ORDER):
                    continue
                d = dict(zip(VAL_ORDER, vals))
                seen[d['stem']] = d
        rows = [seen[k] for k in sorted(seen)]
        with open(p, 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=OUT_ORDER)
            w.writeheader()
            w.writerows(rows)
        print(f'{p.name}: {len(rows)} 行已重排')


if __name__ == '__main__':
    main()
