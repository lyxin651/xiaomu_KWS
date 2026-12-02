#!/usr/bin/env python3
"""双路 KWS 评测 + 事件级 OR 融合。

对每个数据集 × 模型：
  * T0 raw     : 原始音频 → 单路 KWS
  * T1/T2      : TIGER 两路输出分别 → 同一 KWS（各自独立复位）
  * T3/T4      : 两路事件级 OR 融合（不重新推理，直接由 T1/T2 结果合并）

推理完全复用 kws_enhancer_comparison/scripts/evaluate_kws.py（30 ms chunk、
逐样本复位、原判决逻辑不变）。

输出：
  results/kws/<dataset>/<model>__<cond>__spk1.csv / __spk2.csv
  results/kws/<dataset>/<model>__<cond>__or.csv
  results/kws_frames/<dataset>__<model>__<cond>__spk1.npz ...

用法：
  python3 kws_tiger_eval/scripts/run_dual_kws.py --dry-run
  python3 kws_tiger_eval/scripts/run_dual_kws.py --conditions tiger_small --models ctc --limit 3
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / 'kws_enhancer_comparison' / 'scripts'))
CFG_PATH = ROOT / 'kws_tiger_eval' / 'configs' / 'tiger_config.json'
RESULTS = ROOT / 'kws_tiger_eval' / 'results'

import fuse as fz  # noqa: E402

OR_FIELDS = ['sample_id', 'label', 'model_name', 'condition', 'threshold',
             'triggered', 'num_triggers', 'first_trigger_time_ms',
             'trigger_scores', 'trigger_times_ms', 'sources', 'score_kind',
             'status']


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


def read_csv(path):
    if not path.exists():
        return {}
    out = {}
    with open(path, newline='', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            if r.get('sample_id', '').isdigit():
                out[int(r['sample_id'])] = r
    return out


def run_path(ev, ek, model, model_path, items, files, out_csv, npz_path,
             cond_tag, label_tag, no_resume):
    """在给定音频列表上跑一遍流式 KWS。"""
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    done, frames = set(), {}
    if out_csv.exists() and not no_resume:
        done = {sid for sid, r in read_csv(out_csv).items() if r.get('status') == 'ok'}
        if npz_path.exists():
            with np.load(npz_path) as z:
                frames = {int(k): z[k] for k in z.files}
    if no_resume and out_csv.exists():
        out_csv.unlink()
    if not out_csv.exists():
        with open(out_csv, 'w', newline='', encoding='utf-8') as f:
            csv.DictWriter(f, fieldnames=ek.CSV_FIELDS).writeheader()

    n_exist = sum(1 for p in files if Path(p).exists())
    todo = [(it, p) for it, p in zip(items, files)
            if it['sample_id'] not in done and Path(p).exists()]
    print(f'[run] {out_csv.name}: 可评={n_exist} todo={len(todo)} '
          f'(已完成 {len(done)})', flush=True)
    t0 = time.time()
    errors = 0
    for i, (it, wav) in enumerate(todo, 1):
        row = {'sample_id': it['sample_id'], 'audio_condition': label_tag}
        try:
            res, scores = ek.run_one(ev, model, model_path, wav, it['label'])
            row.update(res)
            frames[it['sample_id']] = scores.astype(np.float32)
        except Exception as e:
            errors += 1
            row.update({'label': it['label'], 'model_name': model,
                        'model_file': model_path.name,
                        'threshold': ek.MODEL_SPECS[model]['threshold'],
                        'status': 'error', 'score_kind': ek.MODEL_SPECS[model]['score_kind'],
                        'error': f'{type(e).__name__}: {e}'})
            print(f'  [error] id={it["sample_id"]}: {e}', file=sys.stderr)
        with open(out_csv, 'a', newline='', encoding='utf-8') as f:
            csv.DictWriter(f, fieldnames=ek.CSV_FIELDS).writerow(
                {k: row.get(k, '') for k in ek.CSV_FIELDS})
        if i % 200 == 0:
            np.savez_compressed(npz_path, **{str(k): v for k, v in frames.items()})
            print(f'  ... {i}/{len(todo)}  {time.time() - t0:.0f}s', flush=True)
    np.savez_compressed(npz_path, **{str(k): v for k, v in frames.items()})
    print(f'[done] {out_csv.name}: 新增错误={errors} 用时={time.time() - t0:.0f}s',
          flush=True)


def build_fusion(cfg, ds_name, model, cond, items, out_dir, tag=''):
    """由两路 CSV 直接融合（不重复推理）。"""
    r1 = read_csv(out_dir / f'{model}__{cond}__spk1{tag}.csv')
    r2 = read_csv(out_dir / f'{model}__{cond}__spk2{tag}.csv')
    if not r1 or not r2:
        return None
    cooldown = cfg['fusion']['cooldown_ms']
    or_csv = out_dir / f'{model}__{cond}__or{tag}.csv'
    n = 0
    with open(or_csv, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=OR_FIELDS)
        w.writeheader()
        for it in items:
            sid = it['sample_id']
            a, b = r1.get(sid), r2.get(sid)
            if not a or not b or a.get('status') != 'ok' or b.get('status') != 'ok':
                continue
            fu = fz.fuse_rows(a, b, cooldown_ms=cooldown)
            w.writerow({
                'sample_id': sid, 'label': it['label'], 'model_name': model,
                'condition': f'{cond}_or',
                'threshold': a.get('threshold', ''),
                'triggered': fu['triggered'],
                'num_triggers': fu['num_triggers'],
                'first_trigger_time_ms': (round(fu['first_time_ms'], 1)
                                          if fu['first_time_ms'] is not None else ''),
                'trigger_scores': '|'.join(f'{e["score"]:.6f}' for e in fu['events']),
                'trigger_times_ms': '|'.join(f'{e["time_ms"]:.1f}' for e in fu['events']),
                'sources': '|'.join(e['sources'] for e in fu['events']),
                'score_kind': a.get('score_kind', ''),
                'status': 'ok',
            })
            n += 1
    print(f'[fuse] {or_csv.name}: {n} 条', flush=True)
    return or_csv


def merge_files(patterns, out_path):
    rows = {}
    for pat in patterns:
        for p in sorted(out_path.parent.glob(pat)):
            with open(p, newline='', encoding='utf-8') as f:
                for r in csv.DictReader(f):
                    sid = r.get('sample_id', '')
                    if sid.isdigit():
                        rows[int(sid)] = r
    if not rows:
        return 0
    with open(out_path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(next(iter(rows.values())).keys()))
        w.writeheader()
        for sid in sorted(rows):
            w.writerow(rows[sid])
    return len(rows)


def merge_all(cfg, ds_names, models):
    conds = ['raw', 'tiger_small', 'tiger_tiny']
    for d in cfg['datasets']:
        if d['name'] not in ds_names:
            continue
        out_dir = RESULTS / 'kws' / d['name']
        for model in models:
            for cond in conds:
                suffixes = ['' ] if cond == 'raw' else ['__spk1', '__spk2', '__or']
                for suf in suffixes:
                    base = f'{model}__{cond}{suf}'
                    n = merge_files([f'{base}*.csv'], out_dir / f'{base}.csv')
                    if n:
                        print(f'[merge] {d["name"]}/{base}: {n}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--conditions', nargs='+', default=['raw', 'tiger_small', 'tiger_tiny'])
    ap.add_argument('--datasets', nargs='+', default=None)
    ap.add_argument('--models', nargs='+', default=None)
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--ids', default=None)
    ap.add_argument('--no-resume', action='store_true')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--nshards', type=int, default=1)
    ap.add_argument('--merge', action='store_true')
    args = ap.parse_args()

    cfg = load_cfg()
    models = args.models or cfg['models']
    ds_names = args.datasets or [d['name'] for d in cfg['datasets']]

    if args.merge:
        merge_all(cfg, ds_names, models if args.models else cfg['models'])
        return

    plans = []
    for d in cfg['datasets']:
        if d['name'] not in ds_names:
            continue
        items = scan_items(d, args.limit, args.ids)
        items = [it for it in items if it['sample_id'] % args.nshards == args.shard]
        for cond in args.conditions:
            if cond == 'raw':
                files = [it['path'] for it in items]
                miss = 0
            else:
                base = ROOT / cfg['separated_root'] / cond / d['name']
                files = [str(base / f'{it["stem"]}__spk1.wav') for it in items]
                miss = sum(1 for p in files if not Path(p).exists())
            plans.append((d, cond, items, files, miss))
            print(f'{d["name"]:22s} {cond:12s} 样本={len(items):4d} '
                  f'{"可用" if cond == "raw" else "缺失"}={len(items) - miss if cond != "raw" else len(items)}')
    total = sum(len(i) - m for _, _, i, _, m in plans) * len(models) * 2
    print(f'\n预计推理次数（两路上限）: {total}')
    if args.dry_run:
        return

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
    deploy_dir = ROOT / 'deploy'
    ev = ek.Evaluator(deploy_dir, models)

    for d, cond, items, files, miss in plans:
        files2 = [p.replace('__spk1.wav', '__spk2.wav') for p in files]
        for model in models:
            spec = ek.MODEL_SPECS[model]
            model_path = deploy_dir / spec['module_dir'] / spec['model']
            out_dir = RESULTS / 'kws' / d['name']
            frames_dir = RESULTS / 'kws_frames'
            tag = '' if args.nshards == 1 else f'.shard{args.shard}'
            if cond == 'raw':
                run_path(ev, ek, model, model_path, items, files,
                         out_dir / f'{model}__raw{tag}.csv',
                         frames_dir / f'{d["name"]}__{model}__raw{tag}.npz',
                         cond, 'raw', args.no_resume)
            else:
                run_path(ev, ek, model, model_path, items, files,
                         out_dir / f'{model}__{cond}__spk1{tag}.csv',
                         frames_dir / f'{d["name"]}__{model}__{cond}__spk1{tag}.npz',
                         cond, f'{cond}_spk1', args.no_resume)
                run_path(ev, ek, model, model_path, items, files2,
                         out_dir / f'{model}__{cond}__spk2{tag}.csv',
                         frames_dir / f'{d["name"]}__{model}__{cond}__spk2{tag}.npz',
                         cond, f'{cond}_spk2', args.no_resume)
                build_fusion(cfg, d['name'], model, cond, items, out_dir, tag)


if __name__ == '__main__':
    main()
