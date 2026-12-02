#!/usr/bin/env python3
"""TIGER 复现 Smoke Test：模型加载、分离、两路 KWS、OR 融合的最小闭环。

对每条代表性音频输出：
  * 输入/输出长度、两路 RMS/峰值、两路之和重建误差
  * spk1 / spk2 / OR 的唤醒判决、触发时间、分数
  * 分离前后关键词是否被破坏（是否出现“分离后两路都不触发”）

用法：
  python3 kws_tiger_eval/scripts/smoke_test.py --models tiger_small tiger_tiny
  python3 kws_tiger_eval/scripts/smoke_test.py --ids 0,25,121 --dataset kws_dataset
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / 'kws_enhancer_comparison' / 'scripts'))
CFG_PATH = ROOT / 'kws_tiger_eval' / 'configs' / 'tiger_config.json'
OUT = ROOT / 'kws_tiger_eval' / 'results' / 'smoke_test.json'


def load_cfg():
    with open(CFG_PATH, encoding='utf-8') as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', nargs='+', default=['tiger_small'])
    ap.add_argument('--dataset', default='kws_dataset')
    ap.add_argument('--ids', default=None, help='默认取 3 正 + 2 负')
    ap.add_argument('--device', default='cpu')
    args = ap.parse_args()

    os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')
    cfg = load_cfg()
    import evaluate_kws as ek
    import fuse as fz
    import soundfile as sf
    import tiger_separator as ts

    ds = next(d for d in cfg['datasets'] if d['name'] == args.dataset)
    pos = set(ds.get('positive_ids') or [])
    all_ids = sorted(int(p.stem.split('-')[-1].split('_')[0]) for p in
                     (ROOT / ds['raw_dir']).glob('*.wav'))
    if args.ids:
        ids = [int(x) for x in args.ids.split(',')]
    else:
        pos_ids = [i for i in all_ids if i in pos][:3]
        neg_ids = [i for i in all_ids if i not in pos][:2]
        ids = pos_ids + neg_ids

    deploy = ROOT / 'deploy'
    ev = ek.Evaluator(deploy, cfg['models'])
    report = {'dataset': args.dataset, 'ids': ids, 'models': {}}

    for model_key in args.models:
        t_load = time.perf_counter()
        model = ts.load_model(cfg['tiger_hf_models'][model_key],
                              ROOT / cfg['tiger_cache_dir'],
                              ROOT / cfg['tiger_repo'], device=args.device)
        load_s = time.perf_counter() - t_load
        info = ts.model_info(model)
        print(f'[{model_key}] 加载 {load_s:.1f}s，参数 {info["n_params_million"]} M')
        entry = {'model_info': info, 'load_seconds': round(load_s, 2), 'samples': []}
        for sid in ids:
            import re
            pat = re.compile(ds['filename_pattern'])
            cand = [p for p in sorted((ROOT / ds['raw_dir']).glob('*.wav'))
                    if pat.match(p.name) and int(pat.match(p.name).group(1)) == sid]
            if not cand:
                print(f'  [warn] 找不到 id={sid}')
                continue
            path = cand[0]
            label = 1 if (ds['positives'] == 'all' or sid in pos) else 0
            meta, est = ts.separate_file(model, path, Path('/tmp/tiger_smoke'),
                                         f'{model_key}_{sid}', device=args.device,
                                         write_wav=True)
            row = {'sample_id': sid, 'label': label, **meta}
            paths = [str(path),
                     f'/tmp/tiger_smoke/{model_key}_{sid}__spk1.wav',
                     f'/tmp/tiger_smoke/{model_key}_{sid}__spk2.wav']
            per = []
            for i, p in enumerate(paths):
                spec = ek.MODEL_SPECS['sort']
                res, _ = ek.run_one(ev, 'sort', deploy / spec['module_dir'] / spec['model'],
                                    p, label)
                per.append({'input': ['raw', 'spk1', 'spk2'][i],
                            'triggered': res['triggered'],
                            'num_triggers': res['num_triggers'],
                            'first_ms': res['first_trigger_time_ms'],
                            'frame_score_max': res['frame_score_max']})
            fu = fz.fuse_events({
                'spk1': ([{'time_ms': per[1]['first_ms'],
                           'score': per[1]['frame_score_max']}]
                         if per[1]['triggered'] else []),
                'spk2': ([{'time_ms': per[2]['first_ms'],
                           'score': per[2]['frame_score_max']}]
                         if per[2]['triggered'] else [])})
            row['sort'] = per
            row['or_triggered'] = int(any(x['triggered'] for x in per[1:]))
            row['keyword_survives'] = int(any(x['triggered'] for x in per[1:]))
            entry['samples'].append(row)
            print(f'  id={sid} label={label} len={meta["n_samples_in"]}->'
                  f'{meta["n_samples_out"]} lat={meta["latency_ms"]}ms '
                  f'recon={meta["recon_err_db"]}dB '
                  f'SORT raw={per[0]["triggered"]} spk1={per[1]["triggered"]} '
                  f'spk2={per[2]["triggered"]} OR={row["or_triggered"]}')
        report['models'][model_key] = entry

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2, default=str)
    print(f'[done] -> {OUT}')


if __name__ == '__main__':
    main()
