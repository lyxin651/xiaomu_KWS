#!/usr/bin/env python3
"""TIGER 单条分离的干净基准：延迟、RTF、参数量、峰值内存。

与批量分离（多分片并行，机器被他人占满）不同，这里单进程顺序跑，并记录
运行时 1/5/15 分钟平均负载，便于在报告中说明测量条件。

用法：
  python3 kws_tiger_eval/scripts/bench_tiger.py --models tiger_small tiger_tiny --clips 12
输出：
  kws_tiger_eval/results/bench_<model>.json
"""
import argparse
import json
import os
import resource
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
CFG_PATH = ROOT / 'kws_tiger_eval' / 'configs' / 'tiger_config.json'
RESULTS = ROOT / 'kws_tiger_eval' / 'results'


def load_cfg():
    with open(CFG_PATH, encoding='utf-8') as f:
        return json.load(f)


def pick_clips(n):
    """从 1016_5 纯唤醒集里均匀取 n 条 3 s 音频。"""
    d = ROOT / 'data' / 'raw' / 'kws_dataset_1016_5'
    files = sorted(d.glob('*.wav'))
    if not files:
        raise SystemExit(f'缺少音频 {d}')
    idx = np.linspace(0, len(files) - 1, n).astype(int)
    return [files[i] for i in idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', nargs='+', default=['tiger_small', 'tiger_tiny'])
    ap.add_argument('--clips', type=int, default=12)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--warmup', type=int, default=2)
    args = ap.parse_args()

    os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')
    cfg = load_cfg()
    import torch
    torch.set_num_threads(args.threads)
    import tiger_separator as ts

    clips = pick_clips(args.clips)
    wavs = [sf.read(str(p), dtype='float32')[0] for p in clips]
    RESULTS.mkdir(parents=True, exist_ok=True)

    for key in args.models:
        repo_id = cfg['tiger_hf_models'][key]
        model = ts.load_model(repo_id, ROOT / cfg['tiger_cache_dir'],
                              ROOT / cfg['tiger_repo'], device='cpu')
        info = ts.model_info(model)
        state_bytes = sum(v.numel() * v.element_size()
                          for v in model.state_dict().values())
        for w in wavs[:args.warmup]:
            ts.separate_array(model, w)
        lats, rtf = [], []
        for w in wavs:
            t0 = time.perf_counter()
            est = ts.separate_array(model, w)
            dt = time.perf_counter() - t0
            lats.append(dt * 1000)
            rtf.append(dt / (len(w) / 16000.0))
            assert est.shape[1] == len(w)
        peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        out = {
            **info,
            'weights_mb': round(state_bytes / 1e6, 2),
            'n_clips': len(wavs),
            'clip_sec': round(len(wavs[0]) / 16000.0, 2),
            'torch_threads': args.threads,
            'latency_ms_p50': round(statistics.median(lats), 1),
            'latency_ms_mean': round(statistics.mean(lats), 1),
            'latency_ms_p95': round(float(np.percentile(lats, 95)), 1),
            'rtf_p50': round(statistics.median(rtf), 3),
            'rtf_p95': round(float(np.percentile(rtf, 95)), 3),
            'peak_rss_mb': round(peak_mb, 1),
            'loadavg': [round(x, 2) for x in os.getloadavg()],
        }
        with open(RESULTS / f'bench_{key}.json', 'w', encoding='utf-8') as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
        print(f'[{key}]', json.dumps(out, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
