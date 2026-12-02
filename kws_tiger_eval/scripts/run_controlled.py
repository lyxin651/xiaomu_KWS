#!/usr/bin/env python3
"""受控诊断集（120 条）上的 TIGER 双路 KWS 评测。

对每条混合音频：
  1) TIGER-small / TIGER-tiny 各分离一次，结果缓存到 data/tiger_separated；
  2) 混合原始、spk1、spk2 分别过同一 KWS（逐条复位）；
  3) 两路事件级 OR 融合（500 ms 冷却去重）。

输出：
  results/kws_controlled/<model>__<cond>.csv   逐条（含 kind / sir）
  results/controlled_summary.csv               按 (model, kind, level, condition) 聚合

用法：
  python3 kws_tiger_eval/scripts/run_controlled.py
  python3 kws_tiger_eval/scripts/run_controlled.py --models tiger_small --limit 6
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
sys.path.insert(0, str(ROOT / 'kws_enhancer_comparison' / 'scripts'))
CFG_PATH = ROOT / 'kws_tiger_eval' / 'configs' / 'tiger_config.json'
RESULTS = ROOT / 'kws_tiger_eval' / 'results'

import fuse as fz  # noqa: E402

FIELDS = ['clip_id', 'kind', 'level', 'label', 'model_name', 'condition',
          'threshold', 'triggered', 'num_triggers', 'first_trigger_time_ms',
          'trigger_scores', 'trigger_times_ms', 'sources', 'status', 'error']
SEP_FIELDS = ['stem', 'sample_id', 'dataset', 'model_key', 'n_samples_in',
              'n_samples_out', 'length_match', 'num_sources', 'latency_ms', 'rtf',
              'rms_in_dbfs', 'peak_in_dbfs', 'spk1_rms_dbfs', 'spk1_peak_dbfs',
              'spk1_clip_ratio', 'spk2_rms_dbfs', 'spk2_peak_dbfs',
              'spk2_clip_ratio', 'recon_err_db']


def load_cfg():
    with open(CFG_PATH, encoding='utf-8') as f:
        return json.load(f)


def read_csv(path):
    if not path.exists():
        return {}
    with open(path, newline='', encoding='utf-8') as f:
        return {r['clip_id']: r for r in csv.DictReader(f)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', nargs='+', default=['tiger_small', 'tiger_tiny'])
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--no-resume', action='store_true')
    args = ap.parse_args()

    os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')
    cfg = load_cfg()
    # 单进程内把 ONNX Runtime 限制为单线程：分片运行时避免线程超订（机器为共享节点）
    import onnxruntime as ort
    _orig_session = ort.InferenceSession

    def _limited_session(*a, **kw):
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        kw.setdefault('sess_options', so)
        return _orig_session(*a, **kw)

    ort.InferenceSession = _limited_session

    import evaluate_kws as ek
    import tiger_separator as ts

    cc = cfg['controlled_set']
    meta_path = ROOT / cc['out_dir'] / 'metadata.csv'
    if not meta_path.exists():
        raise SystemExit(f'缺少受控集元数据 {meta_path}，先运行 make_controlled_set.py')
    with open(meta_path, newline='', encoding='utf-8') as f:
        clips = [r for r in csv.DictReader(f)]
    if args.limit:
        clips = clips[:args.limit]
    for c in clips:
        c['label'] = 1 if c['kind'] in ('wake_competing', 'wake_noise') else 0

    deploy_dir = ROOT / 'deploy'
    ev = ek.Evaluator(deploy_dir, cfg['models'])
    out_dir = RESULTS / 'kws_controlled'
    out_dir.mkdir(parents=True, exist_ok=True)

    import torch
    torch.set_num_threads(1)
    for model_key in args.models:
        repo_id = cfg['tiger_hf_models'][model_key]
        model = ts.load_model(repo_id, ROOT / cfg['tiger_cache_dir'],
                              ROOT / cfg['tiger_repo'], device=args.device)
        sep_dir = ROOT / cfg['separated_root'] / model_key / 'tiger_controlled'
        sep_dir.mkdir(parents=True, exist_ok=True)
        sep_csv = RESULTS / 'separation' / f'{model_key}__tiger_controlled.csv'
        if not sep_csv.exists() or args.no_resume:
            with open(sep_csv, 'w', newline='', encoding='utf-8') as f:
                csv.DictWriter(f, fieldnames=['stem', 'sample_id', 'dataset',
                                              'model_key', 'n_samples_in',
                                              'n_samples_out', 'length_match',
                                              'num_sources', 'latency_ms', 'rtf',
                                              'rms_in_dbfs', 'peak_in_dbfs',
                                              'spk1_rms_dbfs', 'spk1_peak_dbfs',
                                              'spk1_clip_ratio', 'spk2_rms_dbfs',
                                              'spk2_peak_dbfs', 'spk2_clip_ratio',
                                              'recon_err_db']).writeheader()

        for c in clips:
            cid = c['clip_id']
            p1 = sep_dir / f'{cid}__spk1.wav'
            p2 = sep_dir / f'{cid}__spk2.wav'
            if args.no_resume or not (p1.exists() and p2.exists()):
                meta, _ = ts.separate_file(
                    model, ROOT / cc['out_dir'] / c['kind'] / f'{cid}__mix.wav',
                    sep_dir, cid, device=args.device)
                meta.update({'sample_id': cid, 'dataset': 'tiger_controlled',
                             'model_key': model_key})
                with open(sep_csv, 'a', newline='', encoding='utf-8') as f:
                    csv.DictWriter(f, fieldnames=SEP_FIELDS,
                                   extrasaction='ignore').writerow(
                        {k: meta.get(k, '') for k in SEP_FIELDS})
                if not p1.exists() or not p2.exists():
                    raise SystemExit(f'分离输出缺失: {cid}')

        for model in cfg['models']:
            spec = ek.MODEL_SPECS[model]
            model_path = deploy_dir / spec['module_dir'] / spec['model']
            targets = [('mix', lambda c: ROOT / cc['out_dir'] / c['kind']
                        / f'{c["clip_id"]}__mix.wav'),
                       ('spk1', lambda c: sep_dir / f'{c["clip_id"]}__spk1.wav'),
                       ('spk2', lambda c: sep_dir / f'{c["clip_id"]}__spk2.wav')]
            per_cond = {}
            for tag, path_fn in targets:
                out_csv = out_dir / f'{model}__{model_key}_{tag}.csv'
                done = {} if args.no_resume else read_csv(out_csv)
                if args.no_resume and out_csv.exists():
                    out_csv.unlink()
                if not out_csv.exists():
                    with open(out_csv, 'w', newline='', encoding='utf-8') as f:
                        csv.DictWriter(f, fieldnames=FIELDS).writeheader()
                todo = [c for c in clips if c['clip_id'] not in done]
                if todo:
                    print(f'[run] {out_csv.name}: todo={len(todo)}', flush=True)
                t0 = time.time()
                for c in todo:
                    row = {'clip_id': c['clip_id'], 'kind': c['kind'],
                           'level': float(c['sir_db']), 'label': c['label'],
                           'model_name': model,
                           'condition': f'{model_key}_{tag}',
                           'threshold': spec['threshold']}
                    try:
                        res, _ = ek.run_one(ev, model, model_path,
                                            str(path_fn(c)), c['label'])
                        row.update({'triggered': res['triggered'],
                                    'num_triggers': res['num_triggers'],
                                    'first_trigger_time_ms': res['first_trigger_time_ms'],
                                    'trigger_scores': res['trigger_scores'],
                                    'trigger_times_ms': res['trigger_times_ms'],
                                    'status': 'ok', 'error': ''})
                    except Exception as e:
                        row.update({'triggered': '', 'num_triggers': '',
                                    'status': 'error',
                                    'error': f'{type(e).__name__}: {e}'})
                    with open(out_csv, 'a', newline='', encoding='utf-8') as f:
                        csv.DictWriter(f, fieldnames=FIELDS).writerow(row)
                if todo:
                    print(f'[done] {out_csv.name}: {len(todo)} 条 '
                          f'{time.time() - t0:.0f}s', flush=True)
                per_cond[tag] = out_csv
            # OR 融合
            r1 = read_csv(per_cond['spk1'])
            r2 = read_csv(per_cond['spk2'])
            or_csv = out_dir / f'{model}__{model_key}_or.csv'
            with open(or_csv, 'w', newline='', encoding='utf-8') as f:
                w = csv.DictWriter(f, fieldnames=FIELDS)
                w.writeheader()
                for c in clips:
                    a, b = r1.get(c['clip_id']), r2.get(c['clip_id'])
                    if not a or not b or a['status'] != 'ok' or b['status'] != 'ok':
                        continue
                    fu = fz.fuse_rows(a, b, cooldown_ms=cfg['fusion']['cooldown_ms'])
                    w.writerow({'clip_id': c['clip_id'], 'kind': c['kind'],
                                'level': float(c['sir_db']), 'label': c['label'],
                                'model_name': model,
                                'condition': f'{model_key}_or',
                                'threshold': a['threshold'],
                                'triggered': fu['triggered'],
                                'num_triggers': fu['num_triggers'],
                                'first_trigger_time_ms': (round(fu['first_time_ms'], 1)
                                                          if fu['first_time_ms'] is not None else ''),
                                'trigger_scores': '|'.join(f'{e["score"]:.6f}'
                                                           for e in fu['events']),
                                'trigger_times_ms': '|'.join(f'{e["time_ms"]:.1f}'
                                                             for e in fu['events']),
                                'sources': '|'.join(e['sources'] for e in fu['events']),
                                'status': 'ok', 'error': ''})

    aggregate(cfg)


def aggregate(cfg):
    """按 (model, kind, level, condition) 聚合触发率。"""
    out_dir = RESULTS / 'kws_controlled'
    rows = []
    for p in sorted(out_dir.glob('*.csv')):
        with open(p, newline='', encoding='utf-8') as f:
            rows.extend([r for r in csv.DictReader(f) if r.get('status') == 'ok'])
    groups = {}
    seen = set()
    for r in rows:
        # 去重：重复启动/续跑可能产生同一 clip 的重复行
        uk = (r['model_name'], r['kind'], r['level'], r['condition'], r['clip_id'])
        if uk in seen:
            continue
        seen.add(uk)
        key = (r['model_name'], r['kind'], float(r['level']), r['condition'])
        groups.setdefault(key, []).append(int(r['triggered']))
    agg_path = RESULTS / 'controlled_summary.csv'
    with open(agg_path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['model', 'kind', 'level_db', 'condition', 'n', 'triggered',
                    'rate'])
        for (model, kind, level, cond), v in sorted(groups.items()):
            w.writerow([model, kind, level, cond, len(v), sum(v),
                        round(sum(v) / len(v), 4)])
    print(f'[agg] -> {agg_path}（{len(groups)} 组）')


if __name__ == '__main__':
    main()
