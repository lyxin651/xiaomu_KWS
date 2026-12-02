#!/usr/bin/env python3
"""实验 A：AGC/固定增益条件 × 3 个 KWS 模型 × 2 个数据集的批量流式评测。

完全复用 kws_enhancer_comparison/scripts/evaluate_kws.py 的推理实现
（Evaluator / run_one / MODEL_SPECS），只替换音频来源：
  raw            -> data/raw/<dataset>/<file>
  其他条件        -> data/agc/<condition>/<dataset>/<file>

输出：
  kws_agc_eval/results/kws/<dataset>/<model>__<condition>[.shardK].csv
  kws_agc_eval/results/kws_frames/<dataset>__<model>__<condition>[.shardK].npz
支持断点续跑（按 sample_id 跳过已完成）与多进程分片（--shard K --nshards N）。

用法：
  python3 kws_agc_eval/scripts/run_kws_eval.py --dry-run
  python3 kws_agc_eval/scripts/run_kws_eval.py --conditions agc_a2 agc_a3 --models ctc
  python3 kws_agc_eval/scripts/run_kws_eval.py --shard 0 --nshards 8
  python3 kws_agc_eval/scripts/run_kws_eval.py --merge      # 合并分片到主 CSV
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
CFG_PATH = ROOT / 'kws_agc_eval' / 'configs' / 'agc_config.json'
sys.path.insert(0, str(ROOT / 'kws_enhancer_comparison' / 'scripts'))

RESULTS = ROOT / 'kws_agc_eval' / 'results'


def load_cfg():
    with open(CFG_PATH, encoding='utf-8') as f:
        return json.load(f)


def scan_items(ds):
    import re
    raw_dir = ROOT / ds['raw_dir']
    pat = re.compile(ds['filename_pattern'])
    pos = set(ds.get('positive_ids') or [])
    items = []
    for p in sorted(raw_dir.glob('*.wav')):
        m = pat.match(p.name)
        if not m:
            continue
        sid = int(m.group(1))
        items.append({'sample_id': sid, 'filename': p.name,
                      'label': 1 if ds['positives'] == 'all' else int(sid in pos)})
    items.sort(key=lambda r: r['sample_id'])
    return items


def audio_path(cfg, ds, cond, filename):
    if cond == 'raw':
        return ROOT / ds['raw_dir'] / filename
    return ROOT / cfg['agc_root'] / cond / ds['name'] / filename


def shard_tag(shard, nshards):
    return '' if nshards == 1 else f'.shard{shard}'


def merge_shards(patterns, out_path, npz_out=None):
    """合并主 CSV 与分片 CSV（按 sample_id 去重，保留最后一条 ok）；轮廓帧分数同理。"""
    rows, order = {}, []
    for pat in patterns:
        for p in sorted(out_path.parent.glob(pat)):
            with open(p, newline='', encoding='utf-8') as f:
                for r in csv.DictReader(f):
                    sid = r.get('sample_id', '')
                    if not sid.isdigit():
                        continue
                    sid = int(sid)
                    if sid not in rows:
                        order.append(sid)
                    rows[sid] = r
    if not rows:
        return 0
    with open(out_path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(next(iter(rows.values())).keys()))
        w.writeheader()
        for sid in sorted(order):
            w.writerow(rows[sid])
    if npz_out is not None:
        frames = {}
        for p in npz_out.parent.glob(npz_out.stem.replace('.', '_') + '*.npz'):
            with np.load(p) as z:
                frames.update({int(k): z[k] for k in z.files})
        if frames:
            np.savez_compressed(npz_out, **{str(k): v for k, v in frames.items()})
    return len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--conditions', nargs='+', default=None)
    ap.add_argument('--datasets', nargs='+', default=None)
    ap.add_argument('--models', nargs='+', default=None)
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--ids', default=None, help='逗号分隔 sample_id（调试）')
    ap.add_argument('--no-resume', action='store_true')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--nshards', type=int, default=1)
    ap.add_argument('--merge', action='store_true', help='合并分片结果后退出')
    args = ap.parse_args()

    cfg = load_cfg()
    conds = args.conditions or list(cfg['conditions'])
    ds_names = args.datasets or [d['name'] for d in cfg['datasets']]
    models = args.models or cfg['models']

    if args.merge:
        for d in cfg['datasets']:
            if d['name'] not in ds_names:
                continue
            for cond in conds:
                for model in models:
                    out = RESULTS / 'kws' / d['name'] / f'{model}__{cond}.csv'
                    n = merge_shards([f'{model}__{cond}*.csv'], out,
                                     RESULTS / 'kws_frames' /
                                     f'{d["name"]}__{model}__{cond}.npz')
                    print(f'[merge] {d["name"]}/{model}__{cond}: {n} 条')
        return

    plans = []
    for d in cfg['datasets']:
        if d['name'] not in ds_names:
            continue
        items = scan_items(d)
        if args.ids:
            keep = {int(x) for x in args.ids.split(',') if x.strip()}
            items = [it for it in items if it['sample_id'] in keep]
        if args.limit:
            items = items[:args.limit]
        for cond in conds:
            missing = [it for it in items
                       if not audio_path(cfg, d, cond, it['filename']).exists()]
            plans.append((d, cond, items, missing))

    total = 0
    for d, cond, items, missing in plans:
        print(f'{d["name"]:22s} {cond:12s} 样本={len(items):4d} 缺失={len(missing):3d} '
              f'模型={len(models)}')
        if missing:
            print(f'  [警告] 缺失示例: {[m["filename"] for m in missing[:3]]}')
        total += (len(items) - len(missing)) * len(models)
    print(f'\n合计推理次数: {total}（分片 {args.shard}/{args.nshards}）')
    if args.dry_run:
        return
    if total == 0:
        raise SystemExit('没有可评测样本：先运行 scripts/process_agc.py 生成音频')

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

    for d, cond, items, missing in plans:
        for model in models:
            spec = ek.MODEL_SPECS[model]
            model_path = deploy_dir / spec['module_dir'] / spec['model']
            out_dir = RESULTS / 'kws' / d['name']
            out_dir.mkdir(parents=True, exist_ok=True)
            tag = shard_tag(args.shard, args.nshards)
            out_csv = out_dir / f'{model}__{cond}{tag}.csv'
            npz_path = (RESULTS / 'kws_frames' /
                        f'{d["name"]}__{model}__{cond}{tag}.npz')
            npz_path.parent.mkdir(parents=True, exist_ok=True)

            done = set()
            frames = {}
            if out_csv.exists() and not args.no_resume:
                with open(out_csv, newline='', encoding='utf-8') as f:
                    for r in csv.DictReader(f):
                        if r.get('status') == 'ok' and r.get('sample_id', '').isdigit():
                            done.add(int(r['sample_id']))
                if npz_path.exists():
                    with np.load(npz_path) as z:
                        frames = {k: z[k] for k in z.files}
            if args.no_resume and out_csv.exists():
                out_csv.unlink()
            if not out_csv.exists():
                with open(out_csv, 'w', newline='', encoding='utf-8') as f:
                    csv.DictWriter(f, fieldnames=ek.CSV_FIELDS).writeheader()

            subset = [it for it in items if it['sample_id'] % args.nshards == args.shard]
            todo = [it for it in subset if it['sample_id'] not in done
                    and audio_path(cfg, d, cond, it['filename']).exists()]
            print(f'\n[run] {d["name"]}/{model}__{cond}{tag}: total={len(subset)} '
                  f'todo={len(todo)} (已完成 {len(done)})', flush=True)
            t0 = time.time()
            errors = 0
            for i, it in enumerate(todo, 1):
                wav = audio_path(cfg, d, cond, it['filename'])
                row = {'sample_id': it['sample_id'], 'audio_condition': cond}
                try:
                    res, scores = ek.run_one(ev, model, model_path, wav, it['label'])
                    row.update(res)
                    frames[str(it['sample_id'])] = scores.astype('float32')
                except Exception as e:   # 单条失败记录为 error，不静默算作未触发
                    errors += 1
                    row.update({'label': it['label'], 'model_name': model,
                                'model_file': model_path.name,
                                'threshold': spec['threshold'], 'status': 'error',
                                'score_kind': spec['score_kind'],
                                'error': f'{type(e).__name__}: {e}'})
                    print(f'  [error] id={it["sample_id"]}: {e}', file=sys.stderr)
                with open(out_csv, 'a', newline='', encoding='utf-8') as f:
                    csv.DictWriter(f, fieldnames=ek.CSV_FIELDS).writerow(
                        {k: row.get(k, '') for k in ek.CSV_FIELDS})
                if i % 100 == 0:
                    np.savez_compressed(npz_path, **frames)
                    print(f'  ... {i}/{len(todo)}  {time.time() - t0:.0f}s', flush=True)

            np.savez_compressed(npz_path, **frames)
            print(f'[done] {d["name"]}/{model}__{cond}{tag}: 新增错误={errors} '
                  f'用时={time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
