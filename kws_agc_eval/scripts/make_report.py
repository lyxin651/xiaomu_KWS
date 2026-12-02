#!/usr/bin/env python3
"""由 results/summary.json 生成 AGC 实验报告（表格自动生成，结论段落人工撰写）。

用法：
  python3 kws_agc_eval/scripts/make_report.py
输出：
  kws_agc_eval/reports/report.md
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RES = ROOT / 'kws_agc_eval' / 'results'
OUT = ROOT / 'kws_agc_eval' / 'reports' / 'report.md'

MODEL_LABEL = {'sort': 'SORT', 'ctc': 'CTC-e7', 'ctc_v23': 'CTC-v23'}
COND_LABEL = {'raw': 'A0 Raw', 'gain_p2': 'A1 +2 dB', 'agc_a2': 'A2 AGC2 温和',
              'agc_a3': 'A3 AGC2 中等', 'agc_a2_cont': 'A2 连续状态',
              'agc_a4': 'A4 AGC2 快收敛（探索）', 'gain_p6': 'A1b +6 dB'}
DS_LABEL = {'kws_dataset': 'kws_dataset（21 正 + 371 负）',
            'kws_dataset_1016_5': 'kws_dataset_1016_5（928 条全正）'}


def pct(v):
    return '—' if v is None else f'{v * 100:.2f}%'


def main():
    with open(RES / 'summary.json', encoding='utf-8') as f:
        s = json.load(f)
    conds = list(s['config']['conditions'])
    runs = s['runs']
    ds_names = sorted({k.split('|')[0] for k in runs})
    lines = ['# 实验 A：WebRTC AGC2 → KWS 评估报告', '',
             '> 本文件的表格由 `kws_agc_eval/scripts/make_report.py` 从 '
             '`results/summary.json` 自动生成。', '']

    # 1 协议
    lines += ['## 1. 实验协议', '',
              f"- 帧/块：AGC 逐帧 10 ms（WebRTC APM 要求），KWS 仍按 {s['config']['chunk_ms']} ms chunk 流式推理",
              '- 每条音频独立复位：AGC 状态、KWS cache/fbank/判决状态全部重建；',
              '  `agc_a2_cont` 例外——整份数据共用一个 AGC 实例，用于对照常开设备的连续状态',
              '- 模型/阈值/判决逻辑未改动：SORT 0.84（连续 3 帧）、CTC-e7/v23 -0.10、500 ms 冷却',
              '- 负样本触发率 = 371 条回采负样本的触发比例，**不是** FA/h', '']
    lines += ['| 条件 | 说明 |', '|---|---|']
    for c in conds:
        lines.append(f'| {c} | {s["config"]["conditions"][c]} |')
    lines.append('')

    # 2 音频层
    lines += ['## 2. 音频层统计', '',
              '| 数据集 | 条件 | n | 输入 RMS 中位 (dBFS) | 增益中位 (dB) | 增益 P05~P95 (dB) | 处理峰值最大 (dBFS) | 削波样本数 | 增益-输入电平 Spearman ρ |',
              '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for key, v in s['audio'].items():
        ds, cond = key.split('|')
        lines.append(f"| {ds} | {COND_LABEL.get(cond, cond)} | {v['n']} | "
                     f"{v['rms_in_median']:.1f} | {v['gain_db_median']:+.2f} | "
                     f"{v['gain_db_p05']:+.1f} ~ {v['gain_db_p95']:+.1f} | "
                     f"{v['peak_out_max_db']:+.1f} | {v['n_clip_gt_0']} | "
                     f"{v.get('spearman_gain_vs_rms_in', '—')} |")
    lines.append('')

    # 3 耗时
    if s['timing']:
        lines += ['### 2.1 AGC 处理耗时（离线，单线程 CPU）', '',
                  '| 数据集 | 条件 | 帧数 | 每帧 p50 (µs) | 每帧 p95 (µs) | 离线 RTF |',
                  '|---|---|---:|---:|---:|---:|']
        for key, v in s['timing'].items():
            ds, cond = key.split('|')
            lines.append(f"| {ds} | {COND_LABEL.get(cond, cond)} | {v['frames']} | "
                         f"{v['frame_us_p50']:.1f} | {v['frame_us_p95']:.1f} | {v['rtf']:.4f} |")
        lines.append('\n> RTF 为 `frames × 10 ms` 的离线处理比，不含端到端唤醒延迟。\n')

    # 4 KWS 指标
    lines += ['## 3. KWS 指标（默认部署阈值）', '']
    for ds in ds_names:
        lines += [f'### {DS_LABEL.get(ds, ds)}', '',
                  '| 模型 | 条件 | TP | FN | FP | TN | Recall | Recall 95% CI | 负样本触发率 | 负样本触发率 95% CI | 新增漏检 | 恢复 | 漏检 McNemar p | 误触发变化 McNemar p |',
                  '|---|---|---:|---:|---:|---:|---:|---|---:|---|---:|---:|---:|---:|']
        for model in ['sort', 'ctc', 'ctc_v23']:
            for cond in conds:
                r = runs.get(f'{ds}|{model}|{cond}')
                if not r:
                    continue
                pp = r.get('paired_pos', {})
                pn = r.get('paired_neg', {})
                lines.append(
                    f"| {MODEL_LABEL[model]} | {COND_LABEL.get(cond, cond)} | "
                    f"{r['tp']} | {r['fn']} | {r['fp']} | {r['tn']} | "
                    f"{pct(r['recall'])} | "
                    f"{pct(r['recall_ci95'][0])}~{pct(r['recall_ci95'][1])} | "
                    f"{pct(r['fpr'])} | "
                    f"{pct(r['neg_rate_ci95'][0])}~{pct(r['neg_rate_ci95'][1])} | "
                    f"{pp.get('raw_only', '—')} | {pp.get('method_only', '—')} | "
                    f"{pp.get('mcnemar_p', '—')} | {pn.get('mcnemar_p', '—')} |")
        lines.append('')

    # 5 预算匹配
    lines += ['## 4. 相同误触发预算下的召回（探索性）', '',
              '> 以 Raw 默认阈值的 FP 数为预算，在阈值网格上取召回最高的阈值。'
              '**该阈值在同一批测试数据上选出，属于探索性结果，不构成独立验证。**', '',
              '| 数据集 | 模型 | 条件 | 预算 FP | 选定阈值 | 该阈值召回 | 该阈值 FP |',
              '|---|---|---|---:|---:|---:|---:|']
    for key, v in s['budget_matched'].items():
        ds, model, cond = key.split('|')
        thr = '—（网格内无阈值满足预算）' if v['threshold'] is None else v['threshold']
        lines.append(f"| {ds} | {MODEL_LABEL[model]} | {COND_LABEL.get(cond, cond)} | "
                     f"{v['fp_budget']} | {thr} | {pct(v['recall'])} | {v['fp'] if v['fp'] is not None else '—'} |")
    lines.append('')

    # 6 逐样本变化
    lines += ['## 5. 逐样本变化（正样本）', '']
    for ds in ds_names:
        for model in ['sort', 'ctc', 'ctc_v23']:
            for cond in [c for c in conds if c != 'raw']:
                r = runs.get(f'{ds}|{model}|{cond}')
                if not r:
                    continue
                pp = r.get('paired_pos', {})
                if not pp:
                    continue
                gained = pp.get('method_only', 0)
                lost = pp.get('raw_only', 0)
                if gained or lost:
                    lines.append(f"- {DS_LABEL.get(ds, ds)} / {MODEL_LABEL[model]} / "
                                 f"{COND_LABEL.get(cond, cond)}：新增漏检 {lost} 条，"
                                 f"恢复 {gained} 条（McNemar p={pp.get('mcnemar_p')}）")
    lines += ['', '逐样本明细见 `results/paired_samples.csv`；'
              '典型漏检/恢复样本的分数曲线见 `results/figures/`。', '']

    # 5.1 弱声样本分析
    weak = s.get('weak_samples') or {}
    if weak:
        lines += ['### 5.1 弱声与边界漏检分析', '',
                  '以 Raw 下漏检的正样本为基准，统计各条件恢复/仍漏检的样本及其输入电平。',
                  '',
                  '| 数据集 | 模型 | 条件 | Raw 漏检 | 恢复 | 仍漏检 | 恢复样本输入 RMS 中位 (dBFS) | 仍漏检样本输入 RMS 中位 (dBFS) | 恢复样本 Raw 分数 → 处理后分数 |',
                  '|---|---|---|---:|---:|---:|---:|---:|---|']
        for key, v in weak.items():
            ds, model, cond = key.split('|')
            if not v['recovered_ids'] and not v['still_missed_ids']:
                continue
            pairs = '; '.join(f'{sid}: {a}→{b}' for sid, a, b in zip(
                v['recovered_ids'], v['raw_score_of_recovered'],
                v['recovered_score']))
            lines.append(
                f"| {ds} | {MODEL_LABEL[model]} | {COND_LABEL.get(cond, cond)} | "
                f"{len(v['base_missed_ids'])} | {len(v['recovered_ids'])} | "
                f"{len(v['still_missed_ids'])} | "
                f"{v.get('recovered_rms_median', '—')} | "
                f"{v.get('still_missed_rms_median', '—')} | {pairs or '—'} |")
        lines.append('')

    figures = sorted((RES / 'figures').glob('*.png')) if (RES / 'figures').exists() else []
    if figures:
        lines += ['## 6. 图表', '']
        for p in figures:
            lines.append(f'![{p.stem}](../results/figures/{p.name})')
        lines.append('')

    # 人工撰写的结论段落放在 conclusion.md，随生成过程一并拼接
    conclusion = OUT.parent / 'conclusion.md'
    if conclusion.exists():
        lines += ['', conclusion.read_text(encoding='utf-8').strip(), '']

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(f'[report] -> {OUT}')


if __name__ == '__main__':
    main()
