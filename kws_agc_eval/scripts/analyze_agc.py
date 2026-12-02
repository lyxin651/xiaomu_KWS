#!/usr/bin/env python3
"""实验 A 结果分析：指标、配对检验、阈值扫描、增益曲线与图表。

输入：
  kws_agc_eval/results/kws/<dataset>/<model>__<condition>.csv
  kws_agc_eval/results/kws_frames/<dataset>__<model>__<condition>.npz
  kws_agc_eval/results/audio_stats/<condition>__<dataset>.csv

输出：
  results/summary.json          全部指标
  results/paired_samples.csv    逐样本配对（raw vs 各条件）
  results/threshold_scan.csv    阈值扫描 + 等误触发预算下的召回
  results/figures/*.png         曲线与分布
  results/report_data.md        报告用的表格片段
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
CFG_PATH = ROOT / 'kws_agc_eval' / 'configs' / 'agc_config.json'
RESULTS = ROOT / 'kws_agc_eval' / 'results'
sys.path.insert(0, str(ROOT / 'kws_enhancer_comparison' / 'scripts'))

import analyze_results as ar  # noqa: E402  复用 mcnemar_exact / read_run / summarize

MODEL_LABEL = {'sort': 'SORT', 'ctc': 'CTC-e7-int8', 'ctc_v23': 'CTC-v23-int8'}
COND_LABEL = {'raw': 'A0 Raw', 'gain_p2': 'A1 +2 dB', 'agc_a2': 'A2 AGC2 温和',
              'agc_a3': 'A3 AGC2 中等', 'agc_a2_cont': 'A2 连续状态'}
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


def cond_dir(model, cond, ds_name):
    return RESULTS / 'kws' / ds_name / f'{model}__{cond}.csv'


def score_triggered_max(model, trace):
    """由逐帧分数曲线还原「是否可能触发」的分辨阈值上界。

    SORT 规则是连续 3 帧 ≥ thr，等价于 3 帧滑窗最小值 ≥ thr；
    CTC 规则是路径分数 ≥ thr（触发后复位只会让分数重新累积，不影响“是否触发”）。
    返回该样本的「判决分数」s*：thr ≤ s* 时会触发。
    """
    if trace is None or len(trace) == 0:
        return -np.inf
    if model == 'sort':
        if len(trace) < 3:
            return -np.inf
        w = np.min(np.lib.stride_tricks.sliding_window_view(trace, 3), axis=1)
        return float(w.max())
    return float(trace.max())


def audio_stats_table(cond, ds_name):
    p = RESULTS / 'audio_stats' / f'{cond}__{ds_name}.csv'
    if not p.exists():
        return {}
    with open(p, newline='', encoding='utf-8') as f:
        return {int(r['sample_id']): r for r in csv.DictReader(f)}


def gain_timing(cond, ds_name):
    """由逐帧 proc_us 统计 AGC 处理耗时（仅 AGC 条件）。"""
    d = RESULTS / 'gain_traces' / cond / ds_name
    if not d.is_dir():
        return {}
    us, n_frames = [], 0
    for p in sorted(d.glob('*.csv')):
        try:
            t = np.genfromtxt(p, delimiter=',', names=True)
        except Exception:
            continue
        if t.size == 0:
            continue
        us.append(np.atleast_1d(t['proc_us']).astype(np.float64))
        n_frames += int(len(t))
    if not us:
        return {}
    allus = np.concatenate(us)
    return {
        'frames': int(n_frames),
        'frame_us_p50': round(float(np.percentile(allus, 50)), 2),
        'frame_us_p95': round(float(np.percentile(allus, 95)), 2),
        'rtf': round(float(allus.sum() / 1e6 / (n_frames * 0.01)), 4),
        'jobs': len(us),
    }


def scan_thresholds(model, frames, labels, thresholds):
    """在给定阈值网格上计算 (recall, 负样本触发率)。"""
    sids = sorted(frames)
    sstar = {sid: score_triggered_max(model, frames[sid]) for sid in sids}
    pos = [sid for sid in sids if labels[sid] == 1]
    neg = [sid for sid in sids if labels[sid] == 0]
    out = []
    for thr in thresholds:
        tp = sum(1 for s in pos if sstar[s] >= thr)
        fp = sum(1 for s in neg if sstar[s] >= thr)
        out.append({'threshold': round(float(thr), 4),
                    'tp': tp, 'n_pos': len(pos),
                    'recall': round(tp / len(pos), 4) if pos else None,
                    'fp': fp, 'n_neg': len(neg),
                    'neg_trigger_rate': round(fp / len(neg), 4) if neg else None})
    return out


def pick_budget_threshold(scan, fp_budget):
    """在给定负样本误触发预算下，选召回最高的阈值（同预算对比，探索性）。"""
    ok = [r for r in scan if r['fp'] <= fp_budget]
    if not ok:
        return None
    best = max(ok, key=lambda r: (r['tp'], r['threshold']))
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', nargs='+', default=None)
    args = ap.parse_args()

    cfg = load_cfg()
    conds = list(cfg['conditions'])
    ds_names = args.datasets or [d['name'] for d in cfg['datasets']]
    summaries = {}
    pairables = []

    summary = {'config': {'chunk_ms': cfg['chunk_ms'],
                          'sample_rate': cfg['sample_rate'],
                          'conditions': {c: cfg['conditions'][c].get('description', '')
                                         for c in conds},
                          'default_threshold': DEFAULT_THRESHOLD},
               'runs': {}, 'threshold_scan': {}, 'budget_matched': {},
               'audio': {}, 'timing': {}}

    for ds_name in ds_names:
        labels = {}
        for model in cfg['models']:
            raw_rows = ar.read_run(cond_dir(model, 'raw', ds_name))
            base = ar.summarize(raw_rows) if raw_rows else None
            for sid, r in raw_rows.items():
                labels[sid] = int(r['label'])
            for cond in conds:
                rows = ar.read_run(cond_dir(model, cond, ds_name))
                if not rows:
                    continue
                s = ar.summarize(rows)
                key = f'{ds_name}|{model}|{cond}'
                summaries[key] = {'dataset': ds_name, 'model': model,
                                  'condition': cond, **s,
                                  'recall_ci95': wilson(s['tp'], s['n_pos']),
                                  'neg_rate_ci95': wilson(s['fp'], s['n_neg'])}
                if base and cond != 'raw':
                    p_pos, p_pos_rows = ar.paired(raw_rows, rows, 1)
                    p_neg, _ = ar.paired(raw_rows, rows, 0)
                    summaries[key]['paired_pos'] = p_pos
                    summaries[key]['paired_neg'] = p_neg
                    for p in p_pos_rows:
                        pairables.append({'dataset': ds_name, 'model': model,
                                          'condition': cond, **p})
                summaries[key]['inference_ms_median'] = round(float(np.median(
                    [float(r['inference_time_ms']) for r in rows.values()
                     if r['status'] == 'ok' and r['inference_time_ms'] != ''])), 2)

    # ---- 阈值扫描 ----
    for ds_name in ds_names:
        for model in cfg['models']:
            grid = cfg['threshold_scan'][model]
            grid = sorted(set(list(grid) + list(np.linspace(min(grid), max(grid), 61))))
            for cond in conds:
                npz = RESULTS / 'kws_frames' / f'{ds_name}__{model}__{cond}.npz'
                if not npz.exists():
                    continue
                with np.load(npz) as z:
                    frames = {int(k): z[k] for k in z.files}
                labels = {}
                rows = ar.read_run(cond_dir(model, cond, ds_name))
                for sid, r in rows.items():
                    labels[sid] = int(r['label'])
                frames = {s: f for s, f in frames.items() if s in labels}
                scan = scan_thresholds(model, frames, labels, grid)
                summary['threshold_scan'][f'{ds_name}|{model}|{cond}'] = scan

    # ---- 等误触发预算对比（raw 默认阈值的 FP 数作为预算）----
    for ds_name in ds_names:
        for model in cfg['models']:
            raw_key = f'{ds_name}|{model}|raw'
            if raw_key not in summaries:
                continue
            budget = summaries[raw_key]['fp']
            for cond in conds:
                key = f'{ds_name}|{model}|{cond}'
                scan = summary['threshold_scan'].get(key)
                if not scan:
                    continue
                best = pick_budget_threshold(scan, budget)
                summary['budget_matched'][key] = {
                    'fp_budget': budget,
                    'threshold': best['threshold'] if best else None,
                    'tp': best['tp'] if best else None,
                    'recall': best['recall'] if best else None,
                    'fp': best['fp'] if best else None,
                }

    # ---- 音频电平统计 ----
    for ds_name in ds_names:
        for cond in conds:
            rows = audio_stats_table(cond, ds_name)
            if not rows:
                continue
            gains = [float(r['gain_db']) for r in rows.values()]
            rms_in = [float(r['rms_in_dbfs']) for r in rows.values()]
            clips = [float(r['clip_ratio']) for r in rows.values()]
            entry = {'n': len(rows),
                     'rms_in_median': round(float(np.median(rms_in)), 2),
                     'gain_db_median': round(float(np.median(gains)), 2),
                     'gain_db_p05': round(float(np.percentile(gains, 5)), 2),
                     'gain_db_p95': round(float(np.percentile(gains, 95)), 2),
                     'peak_out_max_db': round(max(float(r['peak_out_dbfs'])
                                                  for r in rows.values()), 2),
                     'clip_ratio_max': round(max(clips), 6),
                     'n_clip_gt_0': int(sum(1 for c in clips if c > 0))}
            if len(rows) > 2:
                entry['spearman_gain_vs_rms_in'] = round(float(
                    np.corrcoef(np.argsort(np.argsort(rms_in)),
                                np.argsort(np.argsort(gains)))[0, 1]), 4)
            summary['audio'][f'{ds_name}|{cond}'] = entry

    for ds_name in ds_names:
        for cond in conds:
            t = gain_timing(cond, ds_name)
            if t:
                summary['timing'][f'{ds_name}|{cond}'] = t

    # ---- 弱声样本与边界漏检分析：恢复/漏检样本的输入电平 ----
    summary['weak_samples'] = {}
    for ds_name in ds_names:
        stats = audio_stats_table('raw', ds_name)
        for model in cfg['models']:
            raw_rows = ar.read_run(cond_dir(model, 'raw', ds_name))
            if not raw_rows:
                continue
            lvl = {sid: float(stats[sid]['rms_in_dbfs']) for sid in stats}
            base_missed = [int(sid) for sid, r in raw_rows.items()
                           if int(r['label']) == 1 and int(r['triggered']) == 0]
            for cond in conds:
                if cond == 'raw':
                    continue
                rows = ar.read_run(cond_dir(model, cond, ds_name))
                if not rows:
                    continue
                recovered = sorted(sid for sid in base_missed
                                   if sid in rows and int(rows[sid]['triggered']) == 1)
                still = sorted(sid for sid in base_missed
                               if sid in rows and int(rows[sid]['triggered']) == 0)
                entry = {
                    'base_missed_ids': base_missed,
                    'recovered_ids': recovered,
                    'still_missed_ids': still,
                    'recovered_rms_dbfs': [round(lvl[s], 1) for s in recovered
                                           if s in lvl],
                    'still_missed_rms_dbfs': [round(lvl[s], 1) for s in still
                                              if s in lvl],
                    'recovered_score': [round(float(rows[s]['frame_score_max']), 3)
                                        for s in recovered],
                    'raw_score_of_recovered': [round(float(raw_rows[s]['frame_score_max']), 3)
                                               for s in recovered],
                }
                if entry['recovered_rms_dbfs'] and entry['still_missed_rms_dbfs']:
                    entry['recovered_rms_median'] = round(
                        float(np.median(entry['recovered_rms_dbfs'])), 1)
                    entry['still_missed_rms_median'] = round(
                        float(np.median(entry['still_missed_rms_dbfs'])), 1)
                summary['weak_samples'][f'{ds_name}|{model}|{cond}'] = entry

    summary['runs'] = summaries
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / 'summary.json', 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    with open(RESULTS / 'paired_samples.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['dataset', 'model', 'condition',
                                          'sample_id', 'label', 'raw_triggered',
                                          'method_triggered', 'changed',
                                          'raw_num_triggers', 'method_num_triggers',
                                          'raw_frame_score_max',
                                          'method_frame_score_max'])
        w.writeheader()
        for r in pairables:
            w.writerow({k: r.get(k, '') for k in w.fieldnames})
    with open(RESULTS / 'threshold_scan.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['dataset', 'model', 'condition', 'threshold', 'tp', 'n_pos',
                    'recall', 'fp', 'n_neg', 'neg_trigger_rate'])
        for key, scan in summary['threshold_scan'].items():
            ds_name, model, cond = key.split('|')
            for r in scan:
                w.writerow([ds_name, model, cond, r['threshold'], r['tp'],
                            r['n_pos'], r['recall'], r['fp'], r['n_neg'],
                            r['neg_trigger_rate']])
    print(f'[done] {len(summaries)} 组结果 -> {RESULTS / "summary.json"}')

    make_figures(cfg, summary, ds_names)


def make_figures(cfg, summary, ds_names):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig_dir = RESULTS / 'figures'
    fig_dir.mkdir(parents=True, exist_ok=True)
    colors = {'raw': '#444444', 'gain_p2': '#1f77b4', 'agc_a2': '#2ca02c',
              'agc_a3': '#d62728', 'agc_a2_cont': '#9467bd'}

    for ds_name in ds_names:
        # 1) Recall vs 负样本触发率（阈值扫描曲线，默认阈值标星）
        for model in cfg['models']:
            fig, ax = plt.subplots(figsize=(6.4, 4.8))
            drew = False
            for cond in cfg['conditions']:
                scan = summary['threshold_scan'].get(f'{ds_name}|{model}|{cond}')
                if not scan:
                    continue
                pts = [(r['neg_trigger_rate'], r['recall']) for r in scan
                       if r['recall'] is not None and r['neg_trigger_rate'] is not None]
                pts.sort()
                if not pts:
                    continue
                ax.plot([p[0] * 100 for p in pts], [p[1] * 100 for p in pts],
                        marker='.', ms=3, lw=1.2, color=colors.get(cond, None),
                        label=COND_LABEL.get(cond, cond))
                run = summary['runs'].get(f'{ds_name}|{model}|{cond}')
                if run and run['recall'] is not None and run['fpr'] is not None:
                    ax.scatter([run['fpr'] * 100], [run['recall'] * 100], s=45,
                               color=colors.get(cond, None), edgecolor='k', zorder=5)
                drew = True
            if not drew:
                plt.close(fig)
                continue
            ax.set_xlabel('Negative-sample trigger rate / % (371 collected, FA-budget proxy)')
            ax.set_ylabel('Recall on true wake-ups / %')
            ax.set_title(f'{MODEL_LABEL[model]} - {ds_name} - default threshold (star) vs sweep')
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
            fig.tight_layout()
            fig.savefig(fig_dir / f'roc_{ds_name}_{model}.png', dpi=150)
            plt.close(fig)

        # 2) 每条样本的 AGC 增益 vs 输入电平
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        plotted = False
        for ax, cond, title in zip(axes, ['agc_a2', 'agc_a3'],
                                   ['A2 gentle (headroom 8 dB, max +6 dB)',
                                    'A3 moderate (headroom 5 dB, max +12 dB)']):
            for ds_name_i in ds_names:
                rows = audio_stats_table(cond, ds_name_i)
                if not rows:
                    continue
                x = [float(r['rms_in_dbfs']) for r in rows.values()]
                y = [float(r['gain_db']) for r in rows.values()]
                ax.scatter(x, y, s=8, alpha=0.6,
                           label=f'{ds_name_i} (n={len(x)})')
                plotted = True
            ax.set_xlabel('Input RMS / dBFS')
            ax.set_ylabel('Whole-file RMS gain / dB')
            ax.set_title(title)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
        if plotted:
            fig.tight_layout()
            fig.savefig(fig_dir / 'agc_gain_vs_level.png', dpi=150)
        plt.close(fig)

        # 3) 典型增益曲线：弱声 / 中等 / 强声
        for cond in ['agc_a2', 'agc_a3']:
            npz = RESULTS / 'frames' / f'{cond}__{ds_names[0]}__gain.npz'
            if not npz.exists():
                continue
            with np.load(npz) as z:
                traces = {int(k): z[k] for k in z.files}
            stats = audio_stats_table(cond, ds_names[0])
            if not traces or not stats:
                continue
            order = sorted(traces, key=lambda s: float(stats[s]['rms_in_dbfs']))
            picks = [order[0], order[len(order) // 2], order[-1]]
            fig, ax = plt.subplots(figsize=(7.2, 4.2))
            for sid in picks:
                ax.plot(np.arange(len(traces[sid])) * 10 / 1000.0, traces[sid],
                        lw=1.1,
                        label=f'id={sid} in {float(stats[sid]["rms_in_dbfs"]):.1f} dBFS '
                              f'file gain {float(stats[sid]["gain_db"]):+.1f} dB')
            ax.set_xlabel('Time / s')
            ax.set_ylabel('Per-frame measured gain / dB (incl. limiter)')
            ax.set_title(f'{COND_LABEL[cond]} - per-frame gain (weak/median/loud, {ds_names[0]})')
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7)
            fig.tight_layout()
            fig.savefig(fig_dir / f'gain_curve_{cond}.png', dpi=150)
            plt.close(fig)

        # 4) 分数分布：正/负样本 frame_score_max
        for model in cfg['models']:
            fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
            for ax, label, title in zip(axes, [1, 0], ['Positives (21 true wake-ups)',
                                                       'Negatives (371 collected)']):
                for cond in cfg['conditions']:
                    rows = ar.read_run(cond_dir(model, cond, ds_name))
                    vals = [float(r['frame_score_max']) for r in rows.values()
                            if r['status'] == 'ok' and int(r['label']) == label
                            and r['frame_score_max'] != '']
                    if not vals:
                        continue
                    ax.hist(vals, bins=25, alpha=0.45, label=COND_LABEL.get(cond, cond),
                            color=colors.get(cond, None))
                thr = DEFAULT_THRESHOLD[model]
                ax.axvline(thr, color='k', ls='--', lw=1, label=f'default thr {thr}')
                ax.set_title(f'{MODEL_LABEL[model]} - {title}')
                ax.set_xlabel('frame_score_max')
                ax.set_ylabel('Count')
                ax.legend(fontsize=7)
            fig.tight_layout()
            fig.savefig(fig_dir / f'score_dist_{ds_name}_{model}.png', dpi=150)
            plt.close(fig)
    print(f'[figures] -> {fig_dir}')


if __name__ == '__main__':
    main()
