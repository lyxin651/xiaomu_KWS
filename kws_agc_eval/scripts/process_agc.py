#!/usr/bin/env python3
"""实验 A：生成 AGC / 固定增益 音频，并记录增益曲线与电平统计。

条件（见 configs/agc_config.json）：
  raw          原始音频，不改动（只做统计）
  gain_p2      原始 + 2 dB 固定增益
  agc_a2       WebRTC AGC2 温和配置，每条音频复位状态
  agc_a3       WebRTC AGC2 中等配置，每条音频复位状态
  agc_a2_cont  WebRTC AGC2 温和配置，整份数据共用一个实例（模拟常开设备）

输出：
  data/agc/<condition>/<dataset>/<原文件名>.wav   float32，长度与原始一致
  results/audio_stats/<condition>__<dataset>.csv  逐条电平/增益统计
  results/frames/<condition>__<dataset>__gain.npz 逐帧增益曲线（key=sample_id）

支持断点续跑：已存在且可读、长度一致的 WAV 跳过；--no-resume 强制重算。

用法：
  python3 kws_agc_eval/scripts/process_agc.py --conditions agc_a2 --
  python3 kws_agc_eval/scripts/process_agc.py            # 全部条件
  python3 kws_agc_eval/scripts/process_agc.py --dry-run
"""
import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CFG_PATH = ROOT / 'kws_agc_eval' / 'configs' / 'agc_config.json'
BIN = ROOT / 'kws_agc_eval' / 'bin' / 'agc2_cli'
ARGS = {'procs': 1}   # 全局并行进程数（由 --procs 设置）


def load_cfg():
    with open(CFG_PATH, encoding='utf-8') as f:
        return json.load(f)


def scan_items(ds, limit=None, ids=None):
    import re
    raw_dir = ROOT / ds['raw_dir']
    if not raw_dir.is_dir():
        raise SystemExit(f'缺少原始音频目录: {raw_dir}')
    pat = re.compile(ds['filename_pattern'])
    pos = set(ds.get('positive_ids') or [])
    items = []
    for p in sorted(raw_dir.glob('*.wav')):
        m = pat.match(p.name)
        if not m:
            continue
        sid = int(m.group(1))
        label = 1 if ds['positives'] == 'all' else int(sid in pos)
        items.append({'sample_id': sid, 'filename': p.name, 'label': label,
                      'raw_path': str(p)})
    items.sort(key=lambda r: r['sample_id'])
    if ids:
        keep = {int(x) for x in ids.split(',') if x.strip()}
        items = [it for it in items if it['sample_id'] in keep]
    if limit:
        items = items[:limit]
    return items


def out_path(cfg, cond, ds_name, filename):
    return ROOT / cfg['agc_root'] / cond / ds_name / filename


def audio_stats(x, y):
    """x=输入, y=输出；返回电平/削波统计（dBFS，1.0=满刻度）。"""
    eps = 1e-12
    rms_in = float(np.sqrt(np.mean(np.square(x)) + eps))
    rms_out = float(np.sqrt(np.mean(np.square(y)) + eps))
    peak_in = float(np.max(np.abs(x)) + eps)
    peak_out = float(np.max(np.abs(y)) + eps)
    clip = float(np.mean(np.abs(y) >= 0.999))
    return {
        'rms_in_dbfs': round(20 * np.log10(rms_in), 3),
        'rms_out_dbfs': round(20 * np.log10(rms_out), 3),
        'gain_db': round(20 * np.log10(rms_out) - 20 * np.log10(rms_in), 3),
        'peak_in_dbfs': round(20 * np.log10(peak_in), 3),
        'peak_out_dbfs': round(20 * np.log10(peak_out), 3),
        'clip_ratio': round(clip, 6),
        'n_samples': int(len(x)),
        'nan_out': int(np.sum(~np.isfinite(y))),
    }


def is_valid_output(tgt, raw):
    """断点续跑前的完整性校验：可读、采样率一致、帧数与原始相同。"""
    try:
        a, b = sf.info(str(tgt)), sf.info(str(raw))
    except Exception:
        return False
    return (a.frames == b.frames and a.samplerate == b.samplerate
            and a.channels == b.channels)


def _fixed_gain_one(job):
    """固定增益条件：严格线性缩放，不做任何归一化。"""
    src, tgt, g, sr = job
    x, real_sr = sf.read(src, dtype='float32')
    if x.ndim > 1:
        x = x[:, 0]
    if real_sr != sr:
        raise RuntimeError(f'{src}: sr={real_sr} != {sr}')
    sf.write(tgt, (x * g).astype(np.float32), sr, subtype='FLOAT')


def _convert_one(job):
    """raw float32 → WAV；做长度校验，长度不一致直接报错。"""
    raw_out, raw_in, tgt, sr, name = job
    y = np.fromfile(raw_out, dtype='<f4')
    x = np.fromfile(raw_in, dtype='<f4')
    if len(y) != len(x):
        raise RuntimeError(f'长度不一致 {name}: {len(x)} vs {len(y)}')
    sf.write(tgt, y, sr, subtype='FLOAT')


def run_agc_conditions(cfg, conds, dataset_items, no_resume):
    """调用 agc2_cli 批量处理所有 AGC 条件。"""
    if not BIN.exists():
        raise SystemExit(f'缺少 AGC2 可执行文件 {BIN}，先运行 scripts/build_agc2.sh')
    tmp_root = Path(tempfile.mkdtemp(prefix='agc2_'))
    try:
        for cond in conds:
            spec = cfg['conditions'][cond]
            p = spec['params']
            for ds_name, items in dataset_items.items():
                tgt_dir = ROOT / cfg['agc_root'] / cond / ds_name
                tgt_dir.mkdir(parents=True, exist_ok=True)
                todo = []
                for it in items:
                    tgt = tgt_dir / it['filename']
                    if not no_resume and is_valid_output(tgt, it['raw_path']):
                        continue
                    todo.append(it)
                print(f'[agc] {cond}/{ds_name}: total={len(items)} todo={len(todo)}',
                      flush=True)
                if not todo:
                    continue
                work = tmp_root / f'{cond}__{ds_name}'
                work.mkdir(parents=True, exist_ok=True)
                manifest = work / 'jobs.tsv'
                stats_dir = ROOT / 'kws_agc_eval' / 'results' / 'gain_traces' / cond / ds_name
                stats_dir.mkdir(parents=True, exist_ok=True)
                with open(manifest, 'w', encoding='utf-8') as f:
                    for it in todo:
                        wav, sr = sf.read(it['raw_path'], dtype='float32')
                        if wav.ndim > 1:
                            wav = wav[:, 0]
                        if sr != cfg['sample_rate']:
                            raise SystemExit(f'{it["raw_path"]}: sr={sr} != {cfg["sample_rate"]}')
                        raw_in = work / f'{it["sample_id"]}.in.f32'
                        raw_out = work / f'{it["sample_id"]}.out.f32'
                        wav.astype('<f4').tofile(raw_in)
                        f.write(f'{raw_in}\t{raw_out}\t'
                                f'{stats_dir / (str(it["sample_id"]) + ".csv")}\t'
                                f'{it["sample_id"]}\n')
                base = [
                    str(BIN),
                    '--sample-rate', str(cfg['sample_rate']),
                    '--headroom-db', str(p['headroom_db']),
                    '--max-gain-db', str(p['max_gain_db']),
                    '--initial-gain-db', str(p['initial_gain_db']),
                    '--max-gain-change-db-s', str(p['max_gain_change_db_per_second']),
                    '--max-output-noise-dbfs', str(p['max_output_noise_level_dbfs']),
                    '--fixed-gain-db', str(p.get('fixed_gain_db', 0.0)),
                ]
                if p.get('high_pass'):
                    base.append('--high-pass')
                t0 = time.time()
                if spec.get('continuous'):
                    # 连续状态条件必须单进程一次跑完，分片会重新初始化 AGC 状态
                    subprocess.run(base + ['--manifest', str(manifest),
                                           '--continuous'], check=True,
                                   stdout=subprocess.DEVNULL, stderr=sys.stderr)
                else:
                    # 每条文件独立复位，可按文件并行：切成 P 份同时跑 P 个 CLI 进程
                    lines = manifest.read_text(encoding='utf-8').splitlines()
                    nproc = max(1, int(ARGS['procs']))
                    step = max(1, (len(lines) + nproc - 1) // nproc)
                    runs = []
                    for i in range(0, len(lines), step):
                        part = work / f'jobs_{i // step}.tsv'
                        part.write_text('\n'.join(lines[i:i + step]) + '\n',
                                        encoding='utf-8')
                        runs.append(part)
                    procs = [subprocess.Popen(base + ['--manifest', str(mf)],
                                              stdout=subprocess.DEVNULL)
                             for mf in runs]
                    for pr in procs:
                        if pr.wait() != 0:
                            raise SystemExit('agc2_cli 子进程失败')
                jobs = [(str(work / f'{it["sample_id"]}.out.f32'),
                         str(work / f'{it["sample_id"]}.in.f32'),
                         str(tgt_dir / it['filename']), cfg['sample_rate'],
                         it['filename']) for it in todo]
                if ARGS['procs'] > 1 and jobs:
                    from multiprocessing import Pool
                    with Pool(ARGS['procs']) as pool:
                        list(pool.imap_unordered(_convert_one, jobs, chunksize=8))
                else:
                    for j in jobs:
                        _convert_one(j)
                print(f'[agc] {cond}/{ds_name} 完成 {len(todo)} 条，'
                      f'{time.time() - t0:.1f}s', flush=True)
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def run_fixed_gain(cfg, conds, dataset_items, no_resume):
    for cond in conds:
        spec = cfg['conditions'][cond]
        g = 10 ** (spec['gain_db'] / 20.0)
        for ds_name, items in dataset_items.items():
            tgt_dir = ROOT / cfg['agc_root'] / cond / ds_name
            tgt_dir.mkdir(parents=True, exist_ok=True)
            todo = [it for it in items
                    if no_resume or not is_valid_output(tgt_dir / it['filename'],
                                                        it['raw_path'])]
            print(f'[gain] {cond}/{ds_name}: total={len(items)} todo={len(todo)}',
                  flush=True)
            jobs = [(it['raw_path'], str(tgt_dir / it['filename']), g,
                     cfg['sample_rate']) for it in todo]
            if ARGS['procs'] > 1 and jobs:
                from multiprocessing import Pool
                with Pool(ARGS['procs']) as pool:
                    list(pool.imap_unordered(_fixed_gain_one, jobs, chunksize=8))
            else:
                for j in jobs:
                    _fixed_gain_one(j)


def collect_stats(cfg, conds, dataset_items):
    res = ROOT / 'kws_agc_eval' / 'results'
    (res / 'audio_stats').mkdir(parents=True, exist_ok=True)
    (res / 'frames').mkdir(parents=True, exist_ok=True)
    fields = ['sample_id', 'label', 'dataset', 'condition', 'duration_sec',
              'rms_in_dbfs', 'rms_out_dbfs', 'gain_db', 'peak_in_dbfs',
              'peak_out_dbfs', 'clip_ratio', 'nan_out', 'gain_p05', 'gain_p50',
              'gain_p95', 'gain_max', 'gain_min', 'n_frames']
    for cond in conds:
        for ds_name, items in dataset_items.items():
            rows, frames = [], {}
            for it in items:
                x, sr = sf.read(it['raw_path'], dtype='float32')
                if x.ndim > 1:
                    x = x[:, 0]
                trace = None
                if cond == 'raw':
                    y = x
                else:
                    p = out_path(cfg, cond, ds_name, it['filename'])
                    y, sr = sf.read(str(p), dtype='float32')
                    if y.ndim > 1:
                        y = y[:, 0]
                    trace_path = (res / 'gain_traces' / cond / ds_name
                                  / f'{it["sample_id"]}.csv')
                    if trace_path.exists():
                        t = np.genfromtxt(trace_path, delimiter=',', names=True)
                        trace = np.atleast_1d(t['gain_db']).astype(np.float32)
                st = audio_stats(x, y)
                row = {'sample_id': it['sample_id'], 'label': it['label'],
                       'dataset': ds_name, 'condition': cond,
                       'duration_sec': round(len(x) / cfg['sample_rate'], 4)}
                row.update(st)
                if trace is not None and len(trace):
                    row.update({'gain_p05': round(float(np.percentile(trace, 5)), 3),
                                'gain_p50': round(float(np.percentile(trace, 50)), 3),
                                'gain_p95': round(float(np.percentile(trace, 95)), 3),
                                'gain_max': round(float(trace.max()), 3),
                                'gain_min': round(float(trace.min()), 3),
                                'n_frames': int(len(trace))})
                    frames[str(it['sample_id'])] = trace
                rows.append(row)
            out_csv = res / 'audio_stats' / f'{cond}__{ds_name}.csv'
            with open(out_csv, 'w', newline='', encoding='utf-8') as f:
                w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
                w.writeheader()
                for r in rows:
                    w.writerow(r)
            if frames:
                np.savez_compressed(res / 'frames' / f'{cond}__{ds_name}__gain.npz',
                                    **frames)
            print(f'[stats] {cond}/{ds_name}: {len(rows)} 条 -> {out_csv.name}',
                  flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--conditions', nargs='+', default=None)
    ap.add_argument('--datasets', nargs='+', default=None)
    ap.add_argument('--no-resume', action='store_true')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--limit', type=int, default=None, help='每个数据集仅取前 N 条（调试）')
    ap.add_argument('--ids', default=None, help='逗号分隔 sample_id（调试）')
    ap.add_argument('--procs', type=int, default=1, help='并行进程数（AGC 分片 / 固定增益）')
    ap.add_argument('--skip-process', action='store_true', help='只重算统计')
    args = ap.parse_args()

    cfg = load_cfg()
    ARGS['procs'] = max(1, args.procs)
    conds = args.conditions or list(cfg['conditions'])
    ds_names = args.datasets or [d['name'] for d in cfg['datasets']]
    bad = [c for c in conds if c not in cfg['conditions']]
    if bad:
        raise SystemExit(f'未知条件 {bad}，可选 {list(cfg["conditions"])}')

    dataset_items = {}
    for d in cfg['datasets']:
        if d['name'] in ds_names:
            dataset_items[d['name']] = scan_items(d, args.limit, args.ids)

    if args.dry_run:
        for name, items in dataset_items.items():
            print(f'{name}: {len(items)} 条（正 {sum(i["label"] for i in items)}）')
        for c in conds:
            print(f'条件 {c}: {cfg["conditions"][c]}')
        print(f'AGC2 可执行文件: {BIN} exists={BIN.exists()}')
        return

    agc_conds = [c for c in conds if cfg['conditions'][c]['type'] == 'agc2']
    gain_conds = [c for c in conds if cfg['conditions'][c]['type'] == 'fixed_gain']
    if not args.skip_process:
        if gain_conds:
            run_fixed_gain(cfg, gain_conds, dataset_items, args.no_resume)
        if agc_conds:
            run_agc_conditions(cfg, agc_conds, dataset_items, args.no_resume)
    collect_stats(cfg, conds, dataset_items)


if __name__ == '__main__':
    main()
