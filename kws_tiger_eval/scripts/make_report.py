#!/usr/bin/env python3
"""由 results/summary.json 生成 TIGER 实验报告（表格自动生成）。

用法：
  python3 kws_tiger_eval/scripts/make_report.py
输出：
  kws_tiger_eval/reports/report.md
"""
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RES = ROOT / 'kws_tiger_eval' / 'results'
OUT = ROOT / 'kws_tiger_eval' / 'reports' / 'report.md'

MODEL_LABEL = {'sort': 'SORT', 'ctc': 'CTC-e7', 'ctc_v23': 'CTC-v23'}
PATH_LABEL = {'raw': 'T0 Raw', 'tiger_small__spk1': 'T1 small·spk1',
              'tiger_small__spk2': 'T2 small·spk2', 'tiger_small__or': 'T3 small·OR',
              'tiger_tiny__spk1': 'T4a tiny·spk1', 'tiger_tiny__spk2': 'T4b tiny·spk2',
              'tiger_tiny__or': 'T5 tiny·OR'}
DS_LABEL = {'kws_dataset': 'kws_dataset（21 正 + 371 负）',
            'kws_dataset_1016_5': 'kws_dataset_1016_5（928 全正）',
            'tiger_controlled': '受控诊断集（120）'}


def pct(v):
    return '—' if v is None else f'{v * 100:.2f}%'


def norm_cond(cond):
    """受控集条件名统一：'tiger_small_mix' → 'raw'，'tiger_small_spk1' → 'tiger_small__spk1'。"""
    for base in ('tiger_small', 'tiger_tiny'):
        for tail, tag in (('_mix', 'raw'), ('_spk1', '__spk1'), ('_spk2', '__spk2'),
                          ('_or', '__or')):
            if cond == base + tail:
                return 'raw' if tag == 'raw' else base + tag
    return cond


def main():
    with open(RES / 'summary.json', encoding='utf-8') as f:
        s = json.load(f)
    runs = s['runs']
    ds_names = sorted({k.split('|')[0] for k in runs})
    conds = ['raw', 'tiger_small__spk1', 'tiger_small__spk2', 'tiger_small__or',
             'tiger_tiny__spk1', 'tiger_tiny__spk2', 'tiger_tiny__or']

    lines = ['# 实验 B：TIGER 双路分离 → 双路 KWS → OR 融合 评估报告', '',
             '> 表格由 `kws_tiger_eval/scripts/make_report.py` 自动生成。', '']

    lines += ['## 1. 分离层审计', '',
              '| 项目 | 值 |', '|---|---|']
    for key, v in s.get('separation', {}).items():
        lines.append(f"| {key} · 样本数 | {v['n']} |")
        lines.append(f"| {key} · 单条耗时 p50 / p95 (ms) | {v['latency_ms_p50']} / {v['latency_ms_p95']} |")
        lines.append(f"| {key} · 离线 RTF p50 | {v['rtf_p50']} |")
        lines.append(f"| {key} · 输出长度全部对齐 | {'是' if v['length_all_match'] else '否'} |")
        lines.append(f"| {key} · 两路之和与输入的重建误差中位 (dB) | {v['recon_err_db_median']} |")
        lines.append(f"| {key} · spk1/spk2 RMS 中位 (dBFS) | {v['spk1_rms_median']} / {v['spk2_rms_median']} |")
        lines.append(f"| {key} · 出现削波的样本数 | {v['n_clipped']} |")
    lines.append('')

    lines += ['## 2. KWS 指标（默认部署阈值）', '']
    for ds in ds_names:
        lines += [f'### {DS_LABEL.get(ds, ds)}', '',
                  '| 模型 | 条件 | TP | FN | FP | TN | Recall | Recall 95% CI | 负样本触发率 | 新增漏检 | 恢复 | 漏检 McNemar p | 误触发 McNemar p |',
                  '|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|']
        for model in ['sort', 'ctc', 'ctc_v23']:
            for cond in conds:
                r = runs.get(f'{ds}|{model}|{cond}')
                if not r:
                    continue
                pp = r.get('paired_pos', {})
                pn = r.get('paired_neg', {})
                lines.append(
                    f"| {MODEL_LABEL[model]} | {PATH_LABEL.get(cond, cond)} | {r['tp']} | "
                    f"{r['fn']} | {r['fp']} | {r['tn']} | {pct(r['recall'])} | "
                    f"{pct(r['recall_ci95'][0])}~{pct(r['recall_ci95'][1])} | "
                    f"{pct(r['fpr'])} | {pp.get('raw_only', '—')} | "
                    f"{pp.get('method_only', '—')} | {pp.get('mcnemar_p', '—')} | "
                    f"{pn.get('mcnemar_p', '—')} |")
        lines.append('')

    if s.get('fusion_sources'):
        lines += ['## 3. 融合事件来源', '',
                  '| 数据集 | 模型 | 条件 | spk1 独有事件 | spk2 独有事件 | 两路同时命中 |',
                  '|---|---|---|---:|---:|---:|']
        for key, v in s['fusion_sources'].items():
            ds, model, cond = key.split('|')
            lines.append(f"| {ds} | {MODEL_LABEL[model]} | {PATH_LABEL.get(cond, cond)} | "
                         f"{v.get('spk1', 0)} | {v.get('spk2', 0)} | {v.get('spk1+spk2', 0)} |")
        lines.append('')

    if s.get('budget_matched'):
        lines += ['## 4. 相同误触发预算下的召回（探索性）', '',
                  '| 数据集 | 模型 | TIGER | 预算 FP | 选定阈值 | OR 召回 | OR FP |',
                  '|---|---|---|---:|---:|---:|---:|']
        for key, v in s['budget_matched'].items():
            ds, model, base = key.split('|')
            lines.append(f"| {ds} | {MODEL_LABEL[model]} | {base} | {v['fp_budget']} | "
                         f"{v['threshold']} | {pct(v['recall_or'])} | {v['fp_or']} |")
        lines.append('')

    ctrl_path = RES / 'controlled_summary.csv'
    if ctrl_path.exists():
        lines += ['## 5. 受控双说话人 / 噪声诊断集', '',
                  '| 模型 | 类别 | 电平 | 条件 | 条数 | 触发 | 触发率 |',
                  '|---|---|---:|---|---:|---:|---:|']
        cells = {}
        with open(ctrl_path, newline='', encoding='utf-8') as f:
            for r in csv.DictReader(f):
                cells[(r['model'], r['kind'], float(r['level_db']),
                       norm_cond(r['condition']))] = r
        cond_order = ['raw', 'tiger_small__spk1', 'tiger_small__spk2',
                      'tiger_small__or', 'tiger_tiny__spk1', 'tiger_tiny__spk2',
                      'tiger_tiny__or']
        for model in ['sort', 'ctc', 'ctc_v23']:
            for kind in ['wake_competing', 'nowake_competing', 'wake_noise']:
                levels = sorted({lv for (m, k, lv, c) in cells
                                 if m == model and k == kind})
                for lv in levels:
                    for cond in cond_order:
                        r = cells.get((model, kind, lv, cond))
                        if not r:
                            continue
                        lines.append(
                            f"| {MODEL_LABEL.get(model, model)} | {kind} | {lv:+.0f} | "
                            f"{PATH_LABEL.get(cond, cond)} | {r['n']} | "
                            f"{r['triggered']} | {pct(float(r['rate']))} |")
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
