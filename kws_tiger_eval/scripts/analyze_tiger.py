#!/usr/bin/env python3
"""TIGER 实验汇总分析：单路 / 双路 OR 融合 / 受控双说话人集。

输入：
  kws_tiger_eval/results/kws/<dataset>/<model>__<cond>[__spk1|__spk2|__or].csv
  kws_tiger_eval/results/separation/<model_key>__<dataset>.csv
  data/tiger_controlled/metadata.csv

输出：
  results/summary.json
  results/paired_samples.csv
  results/threshold_scan.csv
  results/controlled_summary.csv
  results/figures/*.png
"""
import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / 'kws_enhancer_comparison' / 'scripts'))
CFG_PATH = ROOT / 'kws_tiger_eval' / 'configs' / 'tiger_config.json'
RESULTS = ROOT / 'kws_tiger_eval' / 'results'

import analyze_results as ar  # noqa: E402
import fuse as fz  # noqa: E402

MODEL_LABEL = {'sort': 'SORT', 'ctc': 'CTC-e7-int8', 'ctc_v23': 'CTC-v23-int8'}
PATH_LABEL = {'raw': 'T0 Raw', 'tiger_small__spk1': 'T1 small·spk1',
              'tiger_small__spk2': 'T2 small·spk2', 'tiger_small__or': 'T3 small·OR',
              'tiger_tiny__spk1': 'T4a tiny·spk1', 'tiger_tiny__spk2': 'T4b tiny·spk2',
              'tiger_tiny__or': 'T5 tiny·OR'}
DEFAULT_THRESHOLD = {'sort': 0.84, 'ctc': -0.10, 'ctc_v23': -0.10}


def wilson(k, n, z=1.96):
    if n == 0:
        return (None, None)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    r = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (max(0.0, (c - r) / d), min(1.0, (c + r) / d))


def load_cfg():
    with open(CFG_PATH, encoding='utf-8') as f:
        return json.load(f)


def summarize(rows):
    ok = [r for r in rows.values() if r.get('status') == 'ok']
    pos = [r for r in ok if int(r['label']) == 1]
    neg = [r for r in ok if int(r['label']) == 0]
    tp = sum(1 for r in pos if int(r['triggered']) == 1)
    fp = sum(1 for r in neg if int(r['triggered']) == 1)
    return {'n_pos': len(pos), 'n_neg': len(neg), 'tp': tp,
            'fn': len(pos) - tp, 'fp': fp, 'tn': len(neg) - fp,
            'recall': round(tp / len(pos), 4) if pos else None,
            'fpr': round(fp / len(neg), 4) if neg else None,
            'recall_ci95': wilson(tp, len(pos)),
            'fpr_ci95': wilson(fp, len(neg)),
            'missed_pos_ids': sorted(int(r['sample_id']) for r in pos
                                     if int(r['triggered']) == 0),
            'fp_ids': sorted(int(r['sample_id']) for r in neg
                             if int(r['triggered']) == 1)}


def cond_csv(ds_name, model, cond):
    # 文件命名：raw 为 `<model>__raw.csv`，其余为 `<model>__<tiger>__<路径>.csv`
    return RESULTS / 'kws' / ds_name / f'{model}__{cond}.csv'


def read_frame_npz(ds_name, model, cond):
    """读取逐帧分数；支持分片产物 `...__<cond>.shardN.npz`（分片 key 互不重叠）。"""
    base = RESULTS / 'kws_frames' / f'{ds_name}__{model}__{cond}'
    paths = [base.with_suffix('.npz')]
    paths += sorted(base.parent.glob(base.name + '.shard*.npz'))
    out = {}
    for p in paths:
        if not p.exists():
            continue
        with np.load(p) as z:
            for k in z.files:
                out[int(k)] = z[k]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', nargs='+', default=None)
    args = ap.parse_args()
    cfg = load_cfg()
    ds_names = args.datasets or [d['name'] for d in cfg['datasets']]
    models = cfg['models']

    summary = {'config': {'chunk_ms': cfg['chunk_ms'],
                          'fusion': cfg['fusion'],
                          'conditions': cfg['conditions']},
               'runs': {}, 'threshold_scan': {}, 'budget_matched': {},
               'fusion_sources': {}, 'separation': {}, 'controlled': {}}
    paired_rows = []
    cond_list = ['raw', 'tiger_small__spk1', 'tiger_small__spk2', 'tiger_small__or',
                 'tiger_tiny__spk1', 'tiger_tiny__spk2', 'tiger_tiny__or']

    for ds_name in ds_names:
        for model in models:
            raw = ar.read_run(cond_csv(ds_name, model, 'raw'))
            if not raw:
                continue
            for cond in cond_list:
                rows = ar.read_run(cond_csv(ds_name, model, cond))
                if not rows:
                    continue
                s = summarize(rows)
                summary['runs'][f'{ds_name}|{model}|{cond}'] = {
                    'dataset': ds_name, 'model': model, 'condition': cond, **s}
                if cond != 'raw':
                    p_pos, rows_pos = ar.paired(raw, rows, 1)
                    p_neg, _ = ar.paired(raw, rows, 0)
                    summary['runs'][f'{ds_name}|{model}|{cond}']['paired_pos'] = p_pos
                    summary['runs'][f'{ds_name}|{model}|{cond}']['paired_neg'] = p_neg
                    for p in rows_pos:
                        paired_rows.append({'dataset': ds_name, 'model': model,
                                            'condition': cond, **p})
                # OR 融合来源统计
                if cond.endswith('__or'):
                    src = {}
                    for r in rows.values():
                        if r.get('status') != 'ok':
                            continue
                        for t in (r.get('sources') or '').split('|'):
                            if t:
                                src[t] = src.get(t, 0) + 1
                    summary['fusion_sources'][f'{ds_name}|{model}|{cond}'] = src

    # ---- 阈值扫描（按路径，再 OR 合并） ----
    for ds_name in ds_names:
        for model in models:
            grid = sorted(set(cfg['threshold_scan'][model]))
            for base in ['tiger_small', 'tiger_tiny']:
                fr1 = read_frame_npz(ds_name, model, f'{base}__spk1')
                fr2 = read_frame_npz(ds_name, model, f'{base}__spk2')
                if not fr1 or not fr2:
                    continue
                labels = {sid: int(r['label']) for sid, r in
                          ar.read_run(cond_csv(ds_name, model, 'raw')).items()}
                s1 = {sid: fz.score_triggered_max(model, f) for sid, f in fr1.items()}
                s2 = {sid: fz.score_triggered_max(model, f) for sid, f in fr2.items()}
                sids = sorted(set(s1) & set(s2) & set(labels))
                pos = [s for s in sids if labels[s] == 1]
                neg = [s for s in sids if labels[s] == 0]
                scan = []
                for thr in grid:
                    tp1 = sum(1 for s in pos if s1[s] >= thr)
                    tp2 = sum(1 for s in pos if s2[s] >= thr)
                    tpor = sum(1 for s in pos if max(s1[s], s2[s]) >= thr)
                    fp1 = sum(1 for s in neg if s1[s] >= thr)
                    fp2 = sum(1 for s in neg if s2[s] >= thr)
                    fpor = sum(1 for s in neg if max(s1[s], s2[s]) >= thr)
                    scan.append({'threshold': round(float(thr), 4),
                                 'recall_spk1': round(tp1 / len(pos), 4) if pos else None,
                                 'recall_spk2': round(tp2 / len(pos), 4) if pos else None,
                                 'recall_or': round(tpor / len(pos), 4) if pos else None,
                                 'fp_spk1': fp1, 'fp_spk2': fp2, 'fp_or': fpor,
                                 'n_pos': len(pos), 'n_neg': len(neg)})
                summary['threshold_scan'][f'{ds_name}|{model}|{base}'] = scan
                raw_metrics = summary['runs'].get(f'{ds_name}|{model}|raw')
                if raw_metrics:
                    budget = raw_metrics['fp']
                    best = None
                    for r in scan:
                        if r['fp_or'] <= budget:
                            if best is None or r['recall_or'] > best['recall_or']:
                                best = r
                    summary['budget_matched'][f'{ds_name}|{model}|{base}_or'] = {
                        'fp_budget': budget,
                        'threshold': best['threshold'] if best else None,
                        'recall_or': best['recall_or'] if best else None,
                        'fp_or': best['fp_or'] if best else None}

    # ---- 分离耗时 / 输出电平（只读合并后的 CSV，跳过 .shardN 分片） ----
    sep_dir = RESULTS / 'separation'
    for p in sorted(sep_dir.glob('*.csv')) if sep_dir.exists() else []:
        if '.shard' in p.name:
            continue
        with open(p, newline='', encoding='utf-8') as f:
            rows, seen = [], set()
            for r in csv.DictReader(f):
                if r['stem'] in seen:
                    continue
                seen.add(r['stem'])
                rows.append(r)
        if not rows:
            continue
        lat = [float(r['latency_ms']) for r in rows if r['latency_ms']]
        rtfs = [float(r['rtf']) for r in rows if r['rtf']]
        recon = [float(r['recon_err_db']) for r in rows if r['recon_err_db']]
        summary['separation'][p.stem] = {
            'n': len(rows),
            'latency_ms_p50': round(float(np.percentile(lat, 50)), 1),
            'latency_ms_p95': round(float(np.percentile(lat, 95)), 1),
            'rtf_p50': round(float(np.percentile(rtfs, 50)), 4),
            'length_all_match': all(int(r['length_match']) == 1 for r in rows),
            'recon_err_db_median': round(float(np.median(recon)), 2),
            'spk1_rms_median': round(float(np.median(
                [float(r['spk1_rms_dbfs']) for r in rows])), 2),
            'spk2_rms_median': round(float(np.median(
                [float(r['spk2_rms_dbfs']) for r in rows])), 2),
            'n_clipped': sum(1 for r in rows
                             if float(r['spk1_clip_ratio']) > 0
                             or float(r['spk2_clip_ratio']) > 0),
        }

    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / 'summary.json', 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    with open(RESULTS / 'paired_samples.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['dataset', 'model', 'condition', 'sample_id',
                                          'label', 'raw_triggered', 'method_triggered',
                                          'changed', 'raw_num_triggers',
                                          'method_num_triggers',
                                          'raw_frame_score_max',
                                          'method_frame_score_max'])
        w.writeheader()
        for r in paired_rows:
            w.writerow({k: r.get(k, '') for k in w.fieldnames})
    with open(RESULTS / 'threshold_scan.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['dataset', 'model', 'tiger', 'threshold', 'recall_spk1',
                    'recall_spk2', 'recall_or', 'fp_spk1', 'fp_spk2', 'fp_or',
                    'n_pos', 'n_neg'])
        for key, scan in summary['threshold_scan'].items():
            ds_name, model, base = key.split('|')
            for r in scan:
                w.writerow([ds_name, model, base, r['threshold'], r['recall_spk1'],
                            r['recall_spk2'], r['recall_or'], r['fp_spk1'],
                            r['fp_spk2'], r['fp_or'], r['n_pos'], r['n_neg']])
    print(f'[done] -> {RESULTS / "summary.json"}')
    make_figures(cfg, summary, ds_names)


def make_figures(cfg, summary, ds_names):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig_dir = RESULTS / 'figures'
    fig_dir.mkdir(parents=True, exist_ok=True)
    colors = {'raw': '#444444', 'tiger_small__spk1': '#1f77b4',
              'tiger_small__spk2': '#17becf', 'tiger_small__or': '#2ca02c',
              'tiger_tiny__spk1': '#ff7f0e', 'tiger_tiny__spk2': '#f7b6d2',
              'tiger_tiny__or': '#d62728'}

    for ds_name in ds_names:
        for model in cfg['models']:
            scan = summary['threshold_scan'].get(f'{ds_name}|{model}|tiger_small')
            if not scan:
                continue
            pos_only = all(r['n_neg'] == 0 for r in scan)
            fig, ax = plt.subplots(figsize=(6.6, 4.6))
            for key, lab in [('recall_spk1', 'spk1'), ('recall_spk2', 'spk2'),
                             ('recall_or', 'OR fusion')]:
                ys = [r[key] * 100 for r in scan]
                if pos_only:
                    # 纯正样本语料没有负样本：画召回-阈值曲线
                    xs = [r['threshold'] for r in scan]
                else:
                    xs = [r[f'fp_{key.split("_")[1]}'] / r['n_neg'] * 100 for r in scan]
                    order = np.argsort(xs)
                    xs, ys = np.array(xs)[order], np.array(ys)[order]
                ax.plot(xs, ys, marker='.', ms=3, label=lab)
            run = summary['runs'].get(f'{ds_name}|{model}|raw')
            if run and run['recall'] is not None:
                if pos_only:
                    ax.axhline(run['recall'] * 100, ls='--', lw=1, color='k',
                               label='Raw default threshold')
                else:
                    ax.scatter([run['fpr'] * 100], [run['recall'] * 100], marker='*',
                               s=140, color='k', zorder=5,
                               label='Raw default threshold')
            ax.set_xlabel('Threshold' if pos_only
                          else 'Negative-sample trigger rate / %')
            ax.set_ylabel('Recall on true wake-ups / %')
            ax.set_title(f'{MODEL_LABEL[model]} - {ds_name} - TIGER-small threshold sweep')
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
            fig.tight_layout()
            fig.savefig(fig_dir / f'{"recall_thr" if pos_only else "roc"}_{ds_name}_{model}_tiger_small.png',
                        dpi=150)
            plt.close(fig)

    # ---- 受控集 ----
    rates = load_controlled_rates()
    if not rates:
        return
    kinds = ['wake_competing', 'nowake_competing', 'wake_noise']
    for model in cfg['models']:
        fig, axes = plt.subplots(1, len(kinds), figsize=(13, 3.9))
        for ax, kind in zip(axes, kinds):
            conds = ['raw', 'tiger_small__spk1', 'tiger_small__spk2', 'tiger_small__or',
                     'tiger_tiny__or']
            levels = sorted({lv for (m, k, lv, c) in rates if m == model and k == kind})
            for base_cond in conds:
                ys = []
                for lv in levels:
                    v = rates.get((model, kind, lv, base_cond))
                    ys.append(np.nan if v is None else v * 100)
                if all(np.isnan(ys)):
                    continue
                ax.plot(range(len(levels)), ys, marker='o', ms=4,
                        label=PATH_LABEL.get(base_cond, base_cond),
                        color=colors.get(base_cond))
            ax.set_xticks(range(len(levels)))
            ax.set_xticklabels([f'{lv:+.0f} dB' for lv in levels])
            ax.set_title({'wake_competing': 'wake word + competing speaker (SIR)',
                          'nowake_competing': 'no wake word + competing speaker (SIR)',
                          'wake_noise': 'wake word + ambient noise (SNR)'}[kind])
            ax.set_ylabel('Trigger rate / %')
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7)
        fig.suptitle(f'{MODEL_LABEL[model]} - controlled diagnostic set (120 clips)', fontsize=10)
        fig.tight_layout()
        fig.savefig(fig_dir / f'controlled_{model}.png', dpi=150)
        plt.close(fig)
    print(f'[figures] -> {fig_dir}')


def norm_cond(cond):
    """受控集条件名统一：'tiger_small_mix' → 'raw'，'tiger_small_spk1' → 'tiger_small__spk1'。"""
    for base in ('tiger_small', 'tiger_tiny'):
        for tail, tag in (('_mix', 'raw'), ('_spk1', '__spk1'), ('_spk2', '__spk2'),
                          ('_or', '__or')):
            if cond == base + tail:
                return 'raw' if tag == 'raw' else base + tag
    return cond


def load_controlled_rates():
    p = RESULTS / 'controlled_summary.csv'
    if not p.exists():
        return {}
    out = {}
    with open(p, newline='', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            out[(r['model'], r['kind'], float(r['level_db']), norm_cond(r['condition']))] = \
                float(r['rate'])
    return out


if __name__ == '__main__':
    main()
