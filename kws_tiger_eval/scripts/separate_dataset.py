#!/usr/bin/env python3
"""TIGER 批量分离：把数据集每条音频分离成两路 WAV，并记录耗时/电平/重建误差。

输出：
  data/tiger_separated/<model_key>/<dataset>/<stem>__spk1.wav, __spk2.wav
  kws_tiger_eval/results/separation/<model_key>__<dataset>.csv  逐条元信息
断点续跑：两路 WAV 都存在且长度正确才跳过。

用法：
  python3 kws_tiger_eval/scripts/separate_dataset.py --models tiger_small --datasets kws_dataset --limit 5
  python3 kws_tiger_eval/scripts/separate_dataset.py            # 全部
"""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
CFG_PATH = ROOT / 'kws_tiger_eval' / 'configs' / 'tiger_config.json'

RESULT_FIELDS = ['stem', 'sample_id', 'dataset', 'model_key', 'n_samples_in',
                 'n_samples_out', 'length_match', 'num_sources', 'latency_ms',
                 'rtf', 'rms_in_dbfs', 'peak_in_dbfs', 'spk1_rms_dbfs',
                 'spk1_peak_dbfs', 'spk1_clip_ratio', 'spk2_rms_dbfs',
                 'spk2_peak_dbfs', 'spk2_clip_ratio', 'recon_err_db']


def load_cfg():
    with open(CFG_PATH, encoding='utf-8') as f:
        return json.load(f)


def scan_items(ds, limit=None, ids=None):
    import re
    pat = re.compile(ds['filename_pattern'])
    pos = set(ds.get('positive_ids') or [])
    items = []
    for p in sorted((ROOT / ds['raw_dir']).glob('*.wav')):
        m = pat.match(p.name)
        if not m:
            continue
        sid = int(m.group(1))
        items.append({'sample_id': sid, 'stem': Path(p).stem, 'path': str(p),
                      'label': 1 if ds['positives'] == 'all' else int(sid in pos)})
    items.sort(key=lambda r: r['sample_id'])
    if ids:
        keep = {int(x) for x in ids.split(',') if x.strip()}
        items = [it for it in items if it['sample_id'] in keep]
    if limit:
        items = items[:limit]
    return items


def merge_files(patterns, out_path):
    rows = {}
    ref = Path(str(out_path).replace('.csv', '.shard0.csv'))
    scan_dir = out_path.parent
    for pat in patterns:
        for p in sorted(scan_dir.glob(pat)):
            with open(p, newline='', encoding='utf-8') as f:
                for r in csv.DictReader(f):
                    key = (r.get('model_key', ''), r.get('dataset', ''), r.get('stem', ''))
                    rows[key] = r
    if not rows:
        return 0
    with open(out_path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=RESULT_FIELDS, extrasaction='ignore')
        w.writeheader()
        for k in sorted(rows):
            w.writerow(rows[k])
    return len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', nargs='+', default=['tiger_small'])
    ap.add_argument('--datasets', nargs='+', default=None)
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--ids', default=None)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--no-resume', action='store_true')
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--nshards', type=int, default=1)
    ap.add_argument('--merge', action='store_true')
    args = ap.parse_args()

    os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')
    cfg = load_cfg()
    import torch
    torch.set_num_threads(int(os.environ.get('TORCH_THREADS', '1')))
    import tiger_separator as ts

    ds_names = args.datasets or [d['name'] for d in cfg['datasets']]
    res_dir = ROOT / 'kws_tiger_eval' / 'results' / 'separation'
    res_dir.mkdir(parents=True, exist_ok=True)

    if args.merge:
        for model_key in args.models:
            for d in cfg['datasets']:
                if args.datasets and d['name'] not in args.datasets:
                    continue
                base = res_dir / f'{model_key}__{d["name"]}'
                merge_files([f'{base.name}*.csv'], base.with_suffix('.csv'))
        return

    for model_key in args.models:
        repo_id = cfg['tiger_hf_models'][model_key]
        print(f'[load] {model_key} <- {repo_id}', flush=True)
        model = ts.load_model(repo_id, ROOT / cfg['tiger_cache_dir'],
                              ROOT / cfg['tiger_repo'], device=args.device)
        print('[model]', json.dumps(ts.model_info(model), ensure_ascii=False))
        for d in cfg['datasets']:
            if d['name'] not in ds_names:
                continue
            items = scan_items(d, args.limit, args.ids)
            items = [it for it in items if it['sample_id'] % args.nshards == args.shard]
            out_dir = ROOT / cfg['separated_root'] / model_key / d['name']
            tag = '' if args.nshards == 1 else f'.shard{args.shard}'
            out_csv = res_dir / f'{model_key}__{d["name"]}{tag}.csv'
            done = set()
            if out_csv.exists() and not args.no_resume:
                with open(out_csv, newline='', encoding='utf-8') as f:
                    done = {r['stem'] for r in csv.DictReader(f)}
            if not out_csv.exists() or args.no_resume:
                with open(out_csv, 'w', newline='', encoding='utf-8') as f:
                    csv.DictWriter(f, fieldnames=RESULT_FIELDS).writeheader()

            todo = []
            for it in items:
                if not args.no_resume and it['stem'] in done:
                    p1 = out_dir / f'{it["stem"]}__spk1.wav'
                    p2 = out_dir / f'{it["stem"]}__spk2.wav'
                    if p1.exists() and p2.exists():
                        continue
                todo.append(it)
            print(f'[sep] {model_key}/{d["name"]}: total={len(items)} '
                  f'todo={len(todo)}', flush=True)
            t0 = time.time()
            for i, it in enumerate(todo, 1):
                meta, _ = ts.separate_file(model, it['path'], out_dir, it['stem'],
                                           device=args.device)
                meta.update({'sample_id': it['sample_id'],
                             'dataset': d['name'], 'model_key': model_key})
                with open(out_csv, 'a', newline='', encoding='utf-8') as f:
                    csv.DictWriter(f, fieldnames=RESULT_FIELDS).writerow(
                        {k: meta.get(k, '') for k in RESULT_FIELDS})
                if i % 50 == 0:
                    print(f'  ... {i}/{len(todo)}  {time.time() - t0:.0f}s', flush=True)
            print(f'[done] {model_key}/{d["name"]} {len(todo)} 条，'
                  f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
