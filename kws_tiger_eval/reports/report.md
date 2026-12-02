# 实验 B：TIGER 双路分离 → 双路 KWS → OR 融合 评估报告

> 表格由 `kws_tiger_eval/scripts/make_report.py` 自动生成。

## 1. 分离层审计

| 项目 | 值 |
|---|---|
| tiger_small__kws_dataset · 样本数 | 1320 |
| tiger_small__kws_dataset · 单条耗时 p50 / p95 (ms) | 5503.4 / 5874.6 |
| tiger_small__kws_dataset · 离线 RTF p50 | 1.8344 |
| tiger_small__kws_dataset · 输出长度全部对齐 | 是 |
| tiger_small__kws_dataset · 两路之和与输入的重建误差中位 (dB) | -127.87 |
| tiger_small__kws_dataset · spk1/spk2 RMS 中位 (dBFS) | -63.98 / -52.35 |
| tiger_small__kws_dataset · 出现削波的样本数 | 1 |
| tiger_small__kws_dataset_1016_5 · 样本数 | 928 |
| tiger_small__kws_dataset_1016_5 · 单条耗时 p50 / p95 (ms) | 5527.6 / 5884.0 |
| tiger_small__kws_dataset_1016_5 · 离线 RTF p50 | 1.8426 |
| tiger_small__kws_dataset_1016_5 · 输出长度全部对齐 | 是 |
| tiger_small__kws_dataset_1016_5 · 两路之和与输入的重建误差中位 (dB) | -127.6 |
| tiger_small__kws_dataset_1016_5 · spk1/spk2 RMS 中位 (dBFS) | -65.43 / -52.3 |
| tiger_small__kws_dataset_1016_5 · 出现削波的样本数 | 0 |
| tiger_small__tiger_controlled · 样本数 | 120 |
| tiger_small__tiger_controlled · 单条耗时 p50 / p95 (ms) | 5117.0 / 5509.6 |
| tiger_small__tiger_controlled · 离线 RTF p50 | 1.7056 |
| tiger_small__tiger_controlled · 输出长度全部对齐 | 是 |
| tiger_small__tiger_controlled · 两路之和与输入的重建误差中位 (dB) | -131.78 |
| tiger_small__tiger_controlled · spk1/spk2 RMS 中位 (dBFS) | -51.14 / -51.95 |
| tiger_small__tiger_controlled · 出现削波的样本数 | 0 |
| tiger_tiny__kws_dataset · 样本数 | 1320 |
| tiger_tiny__kws_dataset · 单条耗时 p50 / p95 (ms) | 1571.1 / 1753.2 |
| tiger_tiny__kws_dataset · 离线 RTF p50 | 0.5238 |
| tiger_tiny__kws_dataset · 输出长度全部对齐 | 是 |
| tiger_tiny__kws_dataset · 两路之和与输入的重建误差中位 (dB) | -127.87 |
| tiger_tiny__kws_dataset · spk1/spk2 RMS 中位 (dBFS) | -52.56 / -63.03 |
| tiger_tiny__kws_dataset · 出现削波的样本数 | 1 |
| tiger_tiny__kws_dataset_1016_5 · 样本数 | 928 |
| tiger_tiny__kws_dataset_1016_5 · 单条耗时 p50 / p95 (ms) | 1569.5 / 1759.0 |
| tiger_tiny__kws_dataset_1016_5 · 离线 RTF p50 | 0.5232 |
| tiger_tiny__kws_dataset_1016_5 · 输出长度全部对齐 | 是 |
| tiger_tiny__kws_dataset_1016_5 · 两路之和与输入的重建误差中位 (dB) | -127.61 |
| tiger_tiny__kws_dataset_1016_5 · spk1/spk2 RMS 中位 (dBFS) | -52.55 / -63.5 |
| tiger_tiny__kws_dataset_1016_5 · 出现削波的样本数 | 0 |
| tiger_tiny__tiger_controlled · 样本数 | 120 |
| tiger_tiny__tiger_controlled · 单条耗时 p50 / p95 (ms) | 1508.1 / 1637.1 |
| tiger_tiny__tiger_controlled · 离线 RTF p50 | 0.5027 |
| tiger_tiny__tiger_controlled · 输出长度全部对齐 | 是 |
| tiger_tiny__tiger_controlled · 两路之和与输入的重建误差中位 (dB) | -131.81 |
| tiger_tiny__tiger_controlled · spk1/spk2 RMS 中位 (dBFS) | -51.59 / -51.58 |
| tiger_tiny__tiger_controlled · 出现削波的样本数 | 0 |

## 2. KWS 指标（默认部署阈值）

### kws_dataset（21 正 + 371 负）

| 模型 | 条件 | TP | FN | FP | TN | Recall | Recall 95% CI | 负样本触发率 | 新增漏检 | 恢复 | 漏检 McNemar p | 误触发 McNemar p |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| SORT | T0 Raw | 7 | 14 | 102 | 269 | 33.33% | 17.19%~54.63% | 27.49% | — | — | — | — |
| SORT | T1 small·spk1 | 5 | 16 | 1 | 370 | 23.81% | 10.63%~45.09% | 0.27% | 5 | 3 | 0.726562 | 0.0 |
| SORT | T2 small·spk2 | 5 | 16 | 85 | 286 | 23.81% | 10.63%~45.09% | 22.91% | 3 | 1 | 0.625 | 0.0498 |
| SORT | T3 small·OR | 10 | 11 | 86 | 285 | 47.62% | 28.34%~67.63% | 23.18% | 1 | 4 | 0.375 | 0.064018 |
| SORT | T4a tiny·spk1 | 7 | 14 | 89 | 282 | 33.33% | 17.19%~54.63% | 23.99% | 1 | 1 | 1.0 | 0.104789 |
| SORT | T4b tiny·spk2 | 2 | 19 | 2 | 369 | 9.52% | 2.65%~28.91% | 0.54% | 7 | 2 | 0.179688 | 0.0 |
| SORT | T5 tiny·OR | 9 | 12 | 91 | 280 | 42.86% | 24.47%~63.45% | 24.53% | 1 | 3 | 0.625 | 0.177001 |
| CTC-e7 | T0 Raw | 14 | 7 | 14 | 357 | 66.67% | 45.37%~82.81% | 3.77% | — | — | — | — |
| CTC-e7 | T1 small·spk1 | 7 | 14 | 0 | 371 | 33.33% | 17.19%~54.63% | 0.00% | 8 | 1 | 0.039062 | 0.000122 |
| CTC-e7 | T2 small·spk2 | 6 | 15 | 3 | 368 | 28.57% | 13.81%~49.96% | 0.81% | 9 | 1 | 0.021484 | 0.000977 |
| CTC-e7 | T3 small·OR | 13 | 8 | 3 | 368 | 61.90% | 40.88%~79.25% | 0.81% | 3 | 2 | 1.0 | 0.000977 |
| CTC-e7 | T4a tiny·spk1 | 5 | 16 | 4 | 367 | 23.81% | 10.63%~45.09% | 1.08% | 9 | 0 | 0.003906 | 0.001953 |
| CTC-e7 | T4b tiny·spk2 | 3 | 18 | 0 | 371 | 14.29% | 4.98%~34.64% | 0.00% | 11 | 0 | 0.000977 | 0.000122 |
| CTC-e7 | T5 tiny·OR | 8 | 13 | 4 | 367 | 38.10% | 20.75%~59.12% | 1.08% | 6 | 0 | 0.03125 | 0.001953 |
| CTC-v23 | T0 Raw | 6 | 15 | 1 | 370 | 28.57% | 13.81%~49.96% | 0.27% | — | — | — | — |
| CTC-v23 | T1 small·spk1 | 7 | 14 | 0 | 371 | 33.33% | 17.19%~54.63% | 0.00% | 4 | 5 | 1.0 | 1.0 |
| CTC-v23 | T2 small·spk2 | 5 | 16 | 0 | 371 | 23.81% | 10.63%~45.09% | 0.00% | 3 | 2 | 1.0 | 1.0 |
| CTC-v23 | T3 small·OR | 12 | 9 | 0 | 371 | 57.14% | 36.55%~75.53% | 0.00% | 1 | 7 | 0.070312 | 1.0 |
| CTC-v23 | T4a tiny·spk1 | 5 | 16 | 0 | 371 | 23.81% | 10.63%~45.09% | 0.00% | 2 | 1 | 1.0 | 1.0 |
| CTC-v23 | T4b tiny·spk2 | 2 | 19 | 0 | 371 | 9.52% | 2.65%~28.91% | 0.00% | 6 | 2 | 0.289062 | 1.0 |
| CTC-v23 | T5 tiny·OR | 7 | 14 | 0 | 371 | 33.33% | 17.19%~54.63% | 0.00% | 2 | 3 | 1.0 | 1.0 |

### kws_dataset_1016_5（928 全正）

| 模型 | 条件 | TP | FN | FP | TN | Recall | Recall 95% CI | 负样本触发率 | 新增漏检 | 恢复 | 漏检 McNemar p | 误触发 McNemar p |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| SORT | T0 Raw | 920 | 8 | 0 | 0 | 99.14% | 98.31%~99.56% | — | — | — | — | — |
| SORT | T1 small·spk1 | 0 | 928 | 0 | 0 | 0.00% | 0.00%~0.41% | — | 920 | 0 | 0.0 | 1.0 |
| SORT | T2 small·spk2 | 897 | 31 | 0 | 0 | 96.66% | 95.30%~97.64% | — | 31 | 8 | 0.000294 | 1.0 |
| SORT | T3 small·OR | 897 | 31 | 0 | 0 | 96.66% | 95.30%~97.64% | — | 31 | 8 | 0.000294 | 1.0 |
| SORT | T4a tiny·spk1 | 893 | 35 | 0 | 0 | 96.23% | 94.80%~97.28% | — | 35 | 8 | 4.2e-05 | 1.0 |
| SORT | T4b tiny·spk2 | 5 | 923 | 0 | 0 | 0.54% | 0.23%~1.26% | — | 915 | 0 | 0.0 | 1.0 |
| SORT | T5 tiny·OR | 896 | 32 | 0 | 0 | 96.55% | 95.17%~97.55% | — | 32 | 8 | 0.000182 | 1.0 |
| CTC-e7 | T0 Raw | 926 | 2 | 0 | 0 | 99.78% | 99.22%~99.94% | — | — | — | — | — |
| CTC-e7 | T1 small·spk1 | 0 | 928 | 0 | 0 | 0.00% | 0.00%~0.41% | — | 926 | 0 | 0.0 | 1.0 |
| CTC-e7 | T2 small·spk2 | 892 | 36 | 0 | 0 | 96.12% | 94.68%~97.18% | — | 36 | 2 | 0.0 | 1.0 |
| CTC-e7 | T3 small·OR | 892 | 36 | 0 | 0 | 96.12% | 94.68%~97.18% | — | 36 | 2 | 0.0 | 1.0 |
| CTC-e7 | T4a tiny·spk1 | 872 | 56 | 0 | 0 | 93.97% | 92.24%~95.32% | — | 54 | 0 | 0.0 | 1.0 |
| CTC-e7 | T4b tiny·spk2 | 1 | 927 | 0 | 0 | 0.11% | 0.02%~0.61% | — | 925 | 0 | 0.0 | 1.0 |
| CTC-e7 | T5 tiny·OR | 873 | 55 | 0 | 0 | 94.07% | 92.36%~95.42% | — | 53 | 0 | 0.0 | 1.0 |
| CTC-v23 | T0 Raw | 928 | 0 | 0 | 0 | 100.00% | 99.59%~100.00% | — | — | — | — | — |
| CTC-v23 | T1 small·spk1 | 0 | 928 | 0 | 0 | 0.00% | 0.00%~0.41% | — | 928 | 0 | 0.0 | 1.0 |
| CTC-v23 | T2 small·spk2 | 901 | 27 | 0 | 0 | 97.09% | 95.80%~97.99% | — | 27 | 0 | 0.0 | 1.0 |
| CTC-v23 | T3 small·OR | 901 | 27 | 0 | 0 | 97.09% | 95.80%~97.99% | — | 27 | 0 | 0.0 | 1.0 |
| CTC-v23 | T4a tiny·spk1 | 897 | 31 | 0 | 0 | 96.66% | 95.30%~97.64% | — | 31 | 0 | 0.0 | 1.0 |
| CTC-v23 | T4b tiny·spk2 | 1 | 927 | 0 | 0 | 0.11% | 0.02%~0.61% | — | 927 | 0 | 0.0 | 1.0 |
| CTC-v23 | T5 tiny·OR | 898 | 30 | 0 | 0 | 96.77% | 95.42%~97.73% | — | 30 | 0 | 0.0 | 1.0 |

## 3. 融合事件来源

| 数据集 | 模型 | 条件 | spk1 独有事件 | spk2 独有事件 | 两路同时命中 |
|---|---|---|---:|---:|---:|
| kws_dataset | SORT | T3 small·OR | 6 | 94 | 0 |
| kws_dataset | SORT | T5 tiny·OR | 98 | 4 | 0 |
| kws_dataset | CTC-e7 | T3 small·OR | 7 | 9 | 0 |
| kws_dataset | CTC-e7 | T5 tiny·OR | 9 | 3 | 0 |
| kws_dataset | CTC-v23 | T3 small·OR | 7 | 5 | 0 |
| kws_dataset | CTC-v23 | T5 tiny·OR | 5 | 2 | 0 |
| kws_dataset_1016_5 | SORT | T3 small·OR | 0 | 897 | 0 |
| kws_dataset_1016_5 | SORT | T5 tiny·OR | 891 | 3 | 2 |
| kws_dataset_1016_5 | CTC-e7 | T3 small·OR | 0 | 892 | 0 |
| kws_dataset_1016_5 | CTC-e7 | T5 tiny·OR | 872 | 1 | 0 |
| kws_dataset_1016_5 | CTC-v23 | T3 small·OR | 0 | 901 | 0 |
| kws_dataset_1016_5 | CTC-v23 | T5 tiny·OR | 897 | 1 | 0 |

## 4. 相同误触发预算下的召回（探索性）

| 数据集 | 模型 | TIGER | 预算 FP | 选定阈值 | OR 召回 | OR FP |
|---|---|---|---:|---:|---:|---:|
| kws_dataset | SORT | tiger_small_or | 102 | 0.8 | 47.62% | 100 |
| kws_dataset | SORT | tiger_tiny_or | 102 | 0.84 | 42.86% | 91 |
| kws_dataset | CTC-e7 | tiger_small_or | 14 | -1.5 | 66.67% | 7 |
| kws_dataset | CTC-e7 | tiger_tiny_or | 14 | -1.5 | 47.62% | 13 |
| kws_dataset | CTC-v23 | tiger_small_or | 1 | -1.0 | 66.67% | 1 |
| kws_dataset | CTC-v23 | tiger_tiny_or | 1 | -0.25 | 33.33% | 1 |
| kws_dataset_1016_5 | SORT | tiger_small_or | 0 | 0.5 | 97.95% | 0 |
| kws_dataset_1016_5 | SORT | tiger_tiny_or | 0 | 0.5 | 97.52% | 0 |
| kws_dataset_1016_5 | CTC-e7 | tiger_small_or | 0 | -3.0 | 98.49% | 0 |
| kws_dataset_1016_5 | CTC-e7 | tiger_tiny_or | 0 | -3.0 | 99.03% | 0 |
| kws_dataset_1016_5 | CTC-v23 | tiger_small_or | 0 | -3.0 | 98.92% | 0 |
| kws_dataset_1016_5 | CTC-v23 | tiger_tiny_or | 0 | -3.0 | 99.57% | 0 |

## 5. 受控双说话人 / 噪声诊断集

| 模型 | 类别 | 电平 | 条件 | 条数 | 触发 | 触发率 |
|---|---|---:|---|---:|---:|---:|
| SORT | wake_competing | -5 | T0 Raw | 20 | 8 | 40.00% |
| SORT | wake_competing | -5 | T1 small·spk1 | 20 | 6 | 30.00% |
| SORT | wake_competing | -5 | T2 small·spk2 | 20 | 5 | 25.00% |
| SORT | wake_competing | -5 | T3 small·OR | 20 | 11 | 55.00% |
| SORT | wake_competing | -5 | T4a tiny·spk1 | 20 | 3 | 15.00% |
| SORT | wake_competing | -5 | T4b tiny·spk2 | 20 | 4 | 20.00% |
| SORT | wake_competing | -5 | T5 tiny·OR | 20 | 7 | 35.00% |
| SORT | wake_competing | +0 | T0 Raw | 20 | 12 | 60.00% |
| SORT | wake_competing | +0 | T1 small·spk1 | 20 | 11 | 55.00% |
| SORT | wake_competing | +0 | T2 small·spk2 | 20 | 3 | 15.00% |
| SORT | wake_competing | +0 | T3 small·OR | 20 | 14 | 70.00% |
| SORT | wake_competing | +0 | T4a tiny·spk1 | 20 | 5 | 25.00% |
| SORT | wake_competing | +0 | T4b tiny·spk2 | 20 | 5 | 25.00% |
| SORT | wake_competing | +0 | T5 tiny·OR | 20 | 10 | 50.00% |
| SORT | wake_competing | +5 | T0 Raw | 20 | 14 | 70.00% |
| SORT | wake_competing | +5 | T1 small·spk1 | 20 | 4 | 20.00% |
| SORT | wake_competing | +5 | T2 small·spk2 | 20 | 6 | 30.00% |
| SORT | wake_competing | +5 | T3 small·OR | 20 | 10 | 50.00% |
| SORT | wake_competing | +5 | T4a tiny·spk1 | 20 | 11 | 55.00% |
| SORT | wake_competing | +5 | T4b tiny·spk2 | 20 | 1 | 5.00% |
| SORT | wake_competing | +5 | T5 tiny·OR | 20 | 11 | 55.00% |
| SORT | nowake_competing | -5 | T0 Raw | 10 | 2 | 20.00% |
| SORT | nowake_competing | -5 | T1 small·spk1 | 10 | 0 | 0.00% |
| SORT | nowake_competing | -5 | T2 small·spk2 | 10 | 1 | 10.00% |
| SORT | nowake_competing | -5 | T3 small·OR | 10 | 1 | 10.00% |
| SORT | nowake_competing | -5 | T4a tiny·spk1 | 10 | 2 | 20.00% |
| SORT | nowake_competing | -5 | T4b tiny·spk2 | 10 | 0 | 0.00% |
| SORT | nowake_competing | -5 | T5 tiny·OR | 10 | 2 | 20.00% |
| SORT | nowake_competing | +0 | T0 Raw | 10 | 1 | 10.00% |
| SORT | nowake_competing | +0 | T1 small·spk1 | 10 | 0 | 0.00% |
| SORT | nowake_competing | +0 | T2 small·spk2 | 10 | 0 | 0.00% |
| SORT | nowake_competing | +0 | T3 small·OR | 10 | 0 | 0.00% |
| SORT | nowake_competing | +0 | T4a tiny·spk1 | 10 | 0 | 0.00% |
| SORT | nowake_competing | +0 | T4b tiny·spk2 | 10 | 0 | 0.00% |
| SORT | nowake_competing | +0 | T5 tiny·OR | 10 | 0 | 0.00% |
| SORT | nowake_competing | +5 | T0 Raw | 10 | 2 | 20.00% |
| SORT | nowake_competing | +5 | T1 small·spk1 | 10 | 0 | 0.00% |
| SORT | nowake_competing | +5 | T2 small·spk2 | 10 | 0 | 0.00% |
| SORT | nowake_competing | +5 | T3 small·OR | 10 | 0 | 0.00% |
| SORT | nowake_competing | +5 | T4a tiny·spk1 | 10 | 1 | 10.00% |
| SORT | nowake_competing | +5 | T4b tiny·spk2 | 10 | 0 | 0.00% |
| SORT | nowake_competing | +5 | T5 tiny·OR | 10 | 1 | 10.00% |
| SORT | wake_noise | -5 | T0 Raw | 10 | 3 | 30.00% |
| SORT | wake_noise | -5 | T1 small·spk1 | 10 | 4 | 40.00% |
| SORT | wake_noise | -5 | T2 small·spk2 | 10 | 2 | 20.00% |
| SORT | wake_noise | -5 | T3 small·OR | 10 | 6 | 60.00% |
| SORT | wake_noise | -5 | T4a tiny·spk1 | 10 | 1 | 10.00% |
| SORT | wake_noise | -5 | T4b tiny·spk2 | 10 | 3 | 30.00% |
| SORT | wake_noise | -5 | T5 tiny·OR | 10 | 4 | 40.00% |
| SORT | wake_noise | +0 | T0 Raw | 10 | 4 | 40.00% |
| SORT | wake_noise | +0 | T1 small·spk1 | 10 | 1 | 10.00% |
| SORT | wake_noise | +0 | T2 small·spk2 | 10 | 4 | 40.00% |
| SORT | wake_noise | +0 | T3 small·OR | 10 | 5 | 50.00% |
| SORT | wake_noise | +0 | T4a tiny·spk1 | 10 | 1 | 10.00% |
| SORT | wake_noise | +0 | T4b tiny·spk2 | 10 | 3 | 30.00% |
| SORT | wake_noise | +0 | T5 tiny·OR | 10 | 4 | 40.00% |
| SORT | wake_noise | +5 | T0 Raw | 10 | 3 | 30.00% |
| SORT | wake_noise | +5 | T1 small·spk1 | 10 | 1 | 10.00% |
| SORT | wake_noise | +5 | T2 small·spk2 | 10 | 0 | 0.00% |
| SORT | wake_noise | +5 | T3 small·OR | 10 | 1 | 10.00% |
| SORT | wake_noise | +5 | T4a tiny·spk1 | 10 | 2 | 20.00% |
| SORT | wake_noise | +5 | T4b tiny·spk2 | 10 | 0 | 0.00% |
| SORT | wake_noise | +5 | T5 tiny·OR | 10 | 2 | 20.00% |
| CTC-e7 | wake_competing | -5 | T0 Raw | 20 | 3 | 15.00% |
| CTC-e7 | wake_competing | -5 | T1 small·spk1 | 20 | 6 | 30.00% |
| CTC-e7 | wake_competing | -5 | T2 small·spk2 | 20 | 2 | 10.00% |
| CTC-e7 | wake_competing | -5 | T3 small·OR | 20 | 8 | 40.00% |
| CTC-e7 | wake_competing | -5 | T4a tiny·spk1 | 20 | 2 | 10.00% |
| CTC-e7 | wake_competing | -5 | T4b tiny·spk2 | 20 | 4 | 20.00% |
| CTC-e7 | wake_competing | -5 | T5 tiny·OR | 20 | 6 | 30.00% |
| CTC-e7 | wake_competing | +0 | T0 Raw | 20 | 9 | 45.00% |
| CTC-e7 | wake_competing | +0 | T1 small·spk1 | 20 | 6 | 30.00% |
| CTC-e7 | wake_competing | +0 | T2 small·spk2 | 20 | 2 | 10.00% |
| CTC-e7 | wake_competing | +0 | T3 small·OR | 20 | 8 | 40.00% |
| CTC-e7 | wake_competing | +0 | T4a tiny·spk1 | 20 | 4 | 20.00% |
| CTC-e7 | wake_competing | +0 | T4b tiny·spk2 | 20 | 4 | 20.00% |
| CTC-e7 | wake_competing | +0 | T5 tiny·OR | 20 | 8 | 40.00% |
| CTC-e7 | wake_competing | +5 | T0 Raw | 20 | 14 | 70.00% |
| CTC-e7 | wake_competing | +5 | T1 small·spk1 | 20 | 5 | 25.00% |
| CTC-e7 | wake_competing | +5 | T2 small·spk2 | 20 | 7 | 35.00% |
| CTC-e7 | wake_competing | +5 | T3 small·OR | 20 | 12 | 60.00% |
| CTC-e7 | wake_competing | +5 | T4a tiny·spk1 | 20 | 10 | 50.00% |
| CTC-e7 | wake_competing | +5 | T4b tiny·spk2 | 20 | 0 | 0.00% |
| CTC-e7 | wake_competing | +5 | T5 tiny·OR | 20 | 10 | 50.00% |
| CTC-e7 | nowake_competing | -5 | T0 Raw | 10 | 0 | 0.00% |
| CTC-e7 | nowake_competing | -5 | T1 small·spk1 | 10 | 0 | 0.00% |
| CTC-e7 | nowake_competing | -5 | T2 small·spk2 | 10 | 1 | 10.00% |
| CTC-e7 | nowake_competing | -5 | T3 small·OR | 10 | 1 | 10.00% |
| CTC-e7 | nowake_competing | -5 | T4a tiny·spk1 | 10 | 0 | 0.00% |
| CTC-e7 | nowake_competing | -5 | T4b tiny·spk2 | 10 | 0 | 0.00% |
| CTC-e7 | nowake_competing | -5 | T5 tiny·OR | 10 | 0 | 0.00% |
| CTC-e7 | nowake_competing | +0 | T0 Raw | 10 | 0 | 0.00% |
| CTC-e7 | nowake_competing | +0 | T1 small·spk1 | 10 | 0 | 0.00% |
| CTC-e7 | nowake_competing | +0 | T2 small·spk2 | 10 | 0 | 0.00% |
| CTC-e7 | nowake_competing | +0 | T3 small·OR | 10 | 0 | 0.00% |
| CTC-e7 | nowake_competing | +0 | T4a tiny·spk1 | 10 | 0 | 0.00% |
| CTC-e7 | nowake_competing | +0 | T4b tiny·spk2 | 10 | 0 | 0.00% |
| CTC-e7 | nowake_competing | +0 | T5 tiny·OR | 10 | 0 | 0.00% |
| CTC-e7 | nowake_competing | +5 | T0 Raw | 10 | 0 | 0.00% |
| CTC-e7 | nowake_competing | +5 | T1 small·spk1 | 10 | 0 | 0.00% |
| CTC-e7 | nowake_competing | +5 | T2 small·spk2 | 10 | 0 | 0.00% |
| CTC-e7 | nowake_competing | +5 | T3 small·OR | 10 | 0 | 0.00% |
| CTC-e7 | nowake_competing | +5 | T4a tiny·spk1 | 10 | 0 | 0.00% |
| CTC-e7 | nowake_competing | +5 | T4b tiny·spk2 | 10 | 0 | 0.00% |
| CTC-e7 | nowake_competing | +5 | T5 tiny·OR | 10 | 0 | 0.00% |
| CTC-e7 | wake_noise | -5 | T0 Raw | 10 | 6 | 60.00% |
| CTC-e7 | wake_noise | -5 | T1 small·spk1 | 10 | 5 | 50.00% |
| CTC-e7 | wake_noise | -5 | T2 small·spk2 | 10 | 3 | 30.00% |
| CTC-e7 | wake_noise | -5 | T3 small·OR | 10 | 8 | 80.00% |
| CTC-e7 | wake_noise | -5 | T4a tiny·spk1 | 10 | 1 | 10.00% |
| CTC-e7 | wake_noise | -5 | T4b tiny·spk2 | 10 | 7 | 70.00% |
| CTC-e7 | wake_noise | -5 | T5 tiny·OR | 10 | 7 | 70.00% |
| CTC-e7 | wake_noise | +0 | T0 Raw | 10 | 4 | 40.00% |
| CTC-e7 | wake_noise | +0 | T1 small·spk1 | 10 | 1 | 10.00% |
| CTC-e7 | wake_noise | +0 | T2 small·spk2 | 10 | 4 | 40.00% |
| CTC-e7 | wake_noise | +0 | T3 small·OR | 10 | 5 | 50.00% |
| CTC-e7 | wake_noise | +0 | T4a tiny·spk1 | 10 | 0 | 0.00% |
| CTC-e7 | wake_noise | +0 | T4b tiny·spk2 | 10 | 3 | 30.00% |
| CTC-e7 | wake_noise | +0 | T5 tiny·OR | 10 | 3 | 30.00% |
| CTC-e7 | wake_noise | +5 | T0 Raw | 10 | 7 | 70.00% |
| CTC-e7 | wake_noise | +5 | T1 small·spk1 | 10 | 7 | 70.00% |
| CTC-e7 | wake_noise | +5 | T2 small·spk2 | 10 | 0 | 0.00% |
| CTC-e7 | wake_noise | +5 | T3 small·OR | 10 | 7 | 70.00% |
| CTC-e7 | wake_noise | +5 | T4a tiny·spk1 | 10 | 2 | 20.00% |
| CTC-e7 | wake_noise | +5 | T4b tiny·spk2 | 10 | 2 | 20.00% |
| CTC-e7 | wake_noise | +5 | T5 tiny·OR | 10 | 4 | 40.00% |
| CTC-v23 | wake_competing | -5 | T0 Raw | 20 | 2 | 10.00% |
| CTC-v23 | wake_competing | -5 | T1 small·spk1 | 20 | 3 | 15.00% |
| CTC-v23 | wake_competing | -5 | T2 small·spk2 | 20 | 1 | 5.00% |
| CTC-v23 | wake_competing | -5 | T3 small·OR | 20 | 4 | 20.00% |
| CTC-v23 | wake_competing | -5 | T4a tiny·spk1 | 20 | 2 | 10.00% |
| CTC-v23 | wake_competing | -5 | T4b tiny·spk2 | 20 | 1 | 5.00% |
| CTC-v23 | wake_competing | -5 | T5 tiny·OR | 20 | 3 | 15.00% |
| CTC-v23 | wake_competing | +0 | T0 Raw | 20 | 7 | 35.00% |
| CTC-v23 | wake_competing | +0 | T1 small·spk1 | 20 | 6 | 30.00% |
| CTC-v23 | wake_competing | +0 | T2 small·spk2 | 20 | 2 | 10.00% |
| CTC-v23 | wake_competing | +0 | T3 small·OR | 20 | 8 | 40.00% |
| CTC-v23 | wake_competing | +0 | T4a tiny·spk1 | 20 | 4 | 20.00% |
| CTC-v23 | wake_competing | +0 | T4b tiny·spk2 | 20 | 4 | 20.00% |
| CTC-v23 | wake_competing | +0 | T5 tiny·OR | 20 | 8 | 40.00% |
| CTC-v23 | wake_competing | +5 | T0 Raw | 20 | 12 | 60.00% |
| CTC-v23 | wake_competing | +5 | T1 small·spk1 | 20 | 4 | 20.00% |
| CTC-v23 | wake_competing | +5 | T2 small·spk2 | 20 | 6 | 30.00% |
| CTC-v23 | wake_competing | +5 | T3 small·OR | 20 | 10 | 50.00% |
| CTC-v23 | wake_competing | +5 | T4a tiny·spk1 | 20 | 10 | 50.00% |
| CTC-v23 | wake_competing | +5 | T4b tiny·spk2 | 20 | 0 | 0.00% |
| CTC-v23 | wake_competing | +5 | T5 tiny·OR | 20 | 10 | 50.00% |
| CTC-v23 | nowake_competing | -5 | T0 Raw | 10 | 0 | 0.00% |
| CTC-v23 | nowake_competing | -5 | T1 small·spk1 | 10 | 0 | 0.00% |
| CTC-v23 | nowake_competing | -5 | T2 small·spk2 | 10 | 0 | 0.00% |
| CTC-v23 | nowake_competing | -5 | T3 small·OR | 10 | 0 | 0.00% |
| CTC-v23 | nowake_competing | -5 | T4a tiny·spk1 | 10 | 0 | 0.00% |
| CTC-v23 | nowake_competing | -5 | T4b tiny·spk2 | 10 | 0 | 0.00% |
| CTC-v23 | nowake_competing | -5 | T5 tiny·OR | 10 | 0 | 0.00% |
| CTC-v23 | nowake_competing | +0 | T0 Raw | 10 | 0 | 0.00% |
| CTC-v23 | nowake_competing | +0 | T1 small·spk1 | 10 | 0 | 0.00% |
| CTC-v23 | nowake_competing | +0 | T2 small·spk2 | 10 | 0 | 0.00% |
| CTC-v23 | nowake_competing | +0 | T3 small·OR | 10 | 0 | 0.00% |
| CTC-v23 | nowake_competing | +0 | T4a tiny·spk1 | 10 | 0 | 0.00% |
| CTC-v23 | nowake_competing | +0 | T4b tiny·spk2 | 10 | 0 | 0.00% |
| CTC-v23 | nowake_competing | +0 | T5 tiny·OR | 10 | 0 | 0.00% |
| CTC-v23 | nowake_competing | +5 | T0 Raw | 10 | 0 | 0.00% |
| CTC-v23 | nowake_competing | +5 | T1 small·spk1 | 10 | 0 | 0.00% |
| CTC-v23 | nowake_competing | +5 | T2 small·spk2 | 10 | 0 | 0.00% |
| CTC-v23 | nowake_competing | +5 | T3 small·OR | 10 | 0 | 0.00% |
| CTC-v23 | nowake_competing | +5 | T4a tiny·spk1 | 10 | 0 | 0.00% |
| CTC-v23 | nowake_competing | +5 | T4b tiny·spk2 | 10 | 0 | 0.00% |
| CTC-v23 | nowake_competing | +5 | T5 tiny·OR | 10 | 0 | 0.00% |
| CTC-v23 | wake_noise | -5 | T0 Raw | 10 | 3 | 30.00% |
| CTC-v23 | wake_noise | -5 | T1 small·spk1 | 10 | 4 | 40.00% |
| CTC-v23 | wake_noise | -5 | T2 small·spk2 | 10 | 3 | 30.00% |
| CTC-v23 | wake_noise | -5 | T3 small·OR | 10 | 7 | 70.00% |
| CTC-v23 | wake_noise | -5 | T4a tiny·spk1 | 10 | 0 | 0.00% |
| CTC-v23 | wake_noise | -5 | T4b tiny·spk2 | 10 | 2 | 20.00% |
| CTC-v23 | wake_noise | -5 | T5 tiny·OR | 10 | 2 | 20.00% |
| CTC-v23 | wake_noise | +0 | T0 Raw | 10 | 3 | 30.00% |
| CTC-v23 | wake_noise | +0 | T1 small·spk1 | 10 | 1 | 10.00% |
| CTC-v23 | wake_noise | +0 | T2 small·spk2 | 10 | 5 | 50.00% |
| CTC-v23 | wake_noise | +0 | T3 small·OR | 10 | 6 | 60.00% |
| CTC-v23 | wake_noise | +0 | T4a tiny·spk1 | 10 | 1 | 10.00% |
| CTC-v23 | wake_noise | +0 | T4b tiny·spk2 | 10 | 3 | 30.00% |
| CTC-v23 | wake_noise | +0 | T5 tiny·OR | 10 | 4 | 40.00% |
| CTC-v23 | wake_noise | +5 | T0 Raw | 10 | 2 | 20.00% |
| CTC-v23 | wake_noise | +5 | T1 small·spk1 | 10 | 4 | 40.00% |
| CTC-v23 | wake_noise | +5 | T2 small·spk2 | 10 | 0 | 0.00% |
| CTC-v23 | wake_noise | +5 | T3 small·OR | 10 | 4 | 40.00% |
| CTC-v23 | wake_noise | +5 | T4a tiny·spk1 | 10 | 2 | 20.00% |
| CTC-v23 | wake_noise | +5 | T4b tiny·spk2 | 10 | 1 | 10.00% |
| CTC-v23 | wake_noise | +5 | T5 tiny·OR | 10 | 3 | 30.00% |

## 6. 图表

![controlled_ctc](../results/figures/controlled_ctc.png)
![controlled_ctc_v23](../results/figures/controlled_ctc_v23.png)
![controlled_sort](../results/figures/controlled_sort.png)
![recall_thr_kws_dataset_1016_5_ctc_tiger_small](../results/figures/recall_thr_kws_dataset_1016_5_ctc_tiger_small.png)
![recall_thr_kws_dataset_1016_5_ctc_v23_tiger_small](../results/figures/recall_thr_kws_dataset_1016_5_ctc_v23_tiger_small.png)
![recall_thr_kws_dataset_1016_5_sort_tiger_small](../results/figures/recall_thr_kws_dataset_1016_5_sort_tiger_small.png)
![roc_kws_dataset_ctc_tiger_small](../results/figures/roc_kws_dataset_ctc_tiger_small.png)
![roc_kws_dataset_ctc_v23_tiger_small](../results/figures/roc_kws_dataset_ctc_v23_tiger_small.png)
![roc_kws_dataset_sort_tiger_small](../results/figures/roc_kws_dataset_sort_tiger_small.png)


## 7. 复现审计（源码 / 权重 / 许可证 / 因果性 / 资源）

### 7.1 复现对象

| 项目 | 结论 |
|---|---|
| 源码 | `https://github.com/JusperLee/TIGER`，commit `9f18d4a10a7137e1ce8052cfb62215179f1287b6`（2026-04-20 “Create LICENSE”） |
| 许可证 | MIT License，Copyright (c) 2026 Kai Li（李凯） |
| 权重 | HuggingFace `JusperLee/TIGER-speech-small`、`JusperLee/TIGER-speech-tiny`（经 `HF_ENDPOINT=https://hf-mirror.com` 下载） |
| 加载方式 | 官方 `look2hear.models.TIGER.from_pretrained(repo_id)`；未改网络、未重训、未替换任何层 |
| 输入 | `[B, 1, T]` float32，16 kHz 单声道；**不做任何外部归一化**（模型内部 GlobLN 自带归一化） |
| 输出 | `[B, 2, T]`，`istft(..., length=n_samples)` → 输出长度与输入**逐样本一致** |
| STFT | `win=640` / `stride=160`（40 ms 窗、10 ms 帧移），来自权重自带 config，不是仓库默认值 |
| 掩码约束 | 两路实数/虚数掩码之和为 1 → 两路之和 ≈ 输入 |
| 参数量 / 体积 | small 821,932 参数 / 3.29 MB；tiny 102,116 参数 / 0.41 MB（fp32） |

### 7.2 因果性判定（源码核实）

`look2hear/models/tiger.py` 中 `MultiHeadSelfAttention2D.forward` 直接在**整段时间轴**上算
`attn_mat = softmax(QKᵀ/√d)`（`[B', T, T]`，无 causal mask），并把频带维度展平后参与
注意力（全频带）。TIGER 的 `forward` 先对**整段音频**做 STFT，再进入 4 个 `Recurrent` 块，
最后整段 iSTFT。

因此：

1. **TIGER 是非因果、整段（utterance-level）分离模型**，必须拿到完整音频才能输出；
   不能称为流式/低延迟分离。
2. 计算量随帧数按注意力矩阵 `T×T` 增长（3 s ≈ 300 帧；30 s ≈ 3000 帧，注意力量级 ×100）。
3. 本报告所有“RTF/耗时”都是**离线整段**口径，**不等于端到端唤醒延迟**。
   真实部署至少要付出「缓冲区填满 + 整段分离 + 双路 KWS」的串联延迟。

### 7.3 实测资源

| 模型 | 参数量 | 权重 | 单条 3 s p50 | RTF p50 | 峰值 RSS | 测量条件 |
|---|---:|---:|---:|---:|---:|---|
| TIGER-small | 0.82 M | 3.29 MB | 2.15 s | 0.72 | 983 MB | 单进程、4 线程、12 条 3 s、load≈100 |
| TIGER-tiny | 0.10 M | 0.41 MB | 0.80 s | 0.27 | 568 MB | 同上，单独进程 |
| TIGER-small（批量分片） | — | — | 5.50 s | 1.83 | — | 16 分片 × 单线程，机器被他人占满 |
| TIGER-tiny（批量分片） | — | — | 1.57 s | 0.52 | — | 同上 |

> 峰值 RSS 主要由 PyTorch 运行时占据（tiny 空载约 0.5 GB），不是模型权重本身。
> 批量分片口径比干净基准慢 2.5×，是因为 144 核共享节点被他人占满（load 100+），
> 报告以两者并列方式给出，避免把受干扰的批量数字当作模型固有开销。

## 8. 分离层质量

| 指标 | TIGER-small | TIGER-tiny |
|---|---|---|
| 输出长度对齐（1320 条 + 928 条） | 100% | 100% |
| 两路之和 vs 输入重建误差（中位） | −127.9 dB | −127.9 dB |
| 主导路相对输入的 RMS 变化（928 条，中位 / p05） | −0.36 dB / −2.98 dB | −0.56 dB / −3.41 dB |
| 主导路是哪一路（928 条） | spk2 887 / spk1 41 | spk1 871 / spk2 57 |
| 出现削波的样本 | 1 / 1320+928 | 1 / 1320+928 |

三个直接结论：

1. **不存在时间偏移**：`istft(length=n)` 保证逐样本对齐，实测 KWS 触发时刻相对 Raw
   的中位变化为 0 ms（p05~p95 约 −30~+30 ms，即 1 个 30 ms chunk），没有系统性延迟。
2. **不存在整体增益漂移**：主导路电平中位仅下降 0.4~0.6 dB，重建误差 −128 dB。
   因此**不需要**做“按原始 RMS 校准 TIGER 输出”的额外处理；KWS 掉点不是电平造成的。
3. **单说话人会被拆成两路**：928 条纯唤醒语料里，small 把关键词几乎全部放进 spk2
   （spk1 仅 41 条能量更高），tiny 相反（spk1 871 条）。另一路通常接近静音
   （smoke test 中 spk1 帧分数 0.025、RMS ≈ −55 dBFS），说明模型在“只有一个人说话”时
   仍强行二分，把同一说话人的不同成分（语音/残余）拆开。

## 9. 全量真实数据结果（默认部署阈值）

`kws_dataset`（21 真实唤醒 + 371 回采负样本）：

| 模型 | Raw TP/FP | small·spk1 | small·spk2 | **small·OR** | **tiny·OR** |
|---|---|---|---|---|---|
| SORT | 7 / 102 | 5 / 1 | 5 / 85 | **10 / 86** | 9 / 91 |
| CTC-e7 | 14 / 14 | 7 / 0 | 6 / 3 | **13 / 3** | 8 / 4 |
| CTC-v23 | 6 / 1 | 7 / 0 | 5 / 0 | **12 / 0** | 7 / 0 |

`kws_dataset_1016_5`（928 条全为真实唤醒）：

| 模型 | Raw | small·spk1 | small·spk2 | **small·OR** | **tiny·OR** | OR 相对 Raw |
|---|---|---|---|---|---|---|
| SORT | 920 | 0 | 897 | **897** | 896 | −23（p=2.9e-4） |
| CTC-e7 | 926 | 0 | 892 | **892** | 873 | −34（p<1e-4） |
| CTC-v23 | 928 | 0 | 901 | **901** | 898 | −27（p<1e-4） |

**这是本实验最关键的一组数字**：在 928 条真实唤醒上，双路 OR 融合相对 Raw
**净损失 23~34 条**（McNemar p ≤ 3e-4），而新增恢复只有 8/2/0 条。
损失不是电平造成的（见 8.2），也不是时间偏移造成的（见 8.1），而是分离本身
**破坏了「小沐小沐」的声学完整性**——smoke test 里的典型例子 id=25：

```
Raw       : SORT 分数 0.967 → 触发（1900 ms）
small spk1: 0.025（近乎静音）
small spk2: 0.327（关键词被削弱，未达 0.84）
```

在 371 条回采负样本上，TIGER 确实把误触发压下去了（SORT 102→86，CTC-e7 14→3，
CTC-v23 1→0），但代价是在 928 条真实唤醒上掉 23~34 条。**这个交换比例不可接受**。

## 10. 双路 OR 融合：额外收益与额外误触发

| 观察 | 证据 |
|---|---|
| OR ≈ 单路（纯唤醒语料） | 928 条上 small：spk2 897 → OR 897（增益 0）；CTC-v23：901 → 901；CTC-e7：892 → 892 |
| OR 的来源高度集中 | 1016_5 上 small 的 OR 事件 100% 来自 spk2（897/897），spk1 独有 0 条；tiny 反之（891 来自 spk1） |
| OR 在混合语料上才略微受益 | `kws_dataset` 21 正样本：small 单路 spk2 5/21 → OR 10/21，因为正样本按“哪一路能量占优”被分散到两路 |
| OR 不额外增加误触发 | `kws_dataset`：small spk2 误触发 85 → OR 86（+1）；CTC-e7 3 → 3；CTC-v23 0 → 0 |

即：**OR 融合本身既没有明显额外收益，也没有明显额外误触发**，它的作用只是
“把两路里较强的那一路接上”。由于 small 在单人场景几乎总是把关键词放在同一路，
OR 相对单路是冗余的；只有在真实多人重叠、关键词被分到不同路时才会体现价值。
本实验没有观察到这种场景在 928 条近场/远场唤醒语料中的普遍存在。

## 11. 受控双说话人 / 噪声诊断集（120 条）

构造：60 条「唤醒词 + 竞争说话人」、30 条「无唤醒词 + 竞争说话人」、
30 条「唤醒词 + 环境噪声」，SIR/SNR 取 −5 / 0 / +5 dB，随机种子 20261202，
素材全部来自既有回采数据（竞争说话人取三个 KWS 在默认阈值下均不误触发的负样本；
环境噪声由负样本 STFT 相位随机化得到，无可懂语音）。
元信息见 `data/tiger_controlled/metadata.csv`（含素材 ID、增益、实际达到的 SIR）。

**唤醒词 + 竞争说话人（每档 20 条，数值为触发条数）**

| 模型 | 电平 | Raw | small·spk1 | small·spk2 | small·OR | tiny·OR |
|---|---:|---:|---:|---:|---:|---:|
| SORT | −5 dB | 8 | 6 | 5 | 11 | 7 |
| SORT | 0 dB | 12 | 11 | 3 | 14 | 10 |
| SORT | +5 dB | 14 | 4 | 6 | 10 | 11 |
| CTC-e7 | −5 dB | 3 | 6 | 2 | 8 | 6 |
| CTC-e7 | 0 dB | 9 | 6 | 2 | 8 | 8 |
| CTC-e7 | +5 dB | 14 | 5 | 7 | 12 | 10 |
| CTC-v23 | −5 dB | 2 | 3 | 1 | 4 | 3 |
| CTC-v23 | 0 dB | 7 | 6 | 2 | 8 | 8 |
| CTC-v23 | +5 dB | 12 | 4 | 6 | 10 | 10 |

**无唤醒词 + 竞争说话人（每档 10 条，误触发条数）**

| 模型 | 电平 | Raw | small·spk1 | small·spk2 | small·OR | tiny·OR |
|---|---:|---:|---:|---:|---:|---:|
| SORT | −5 dB | 2 | 0 | 1 | 1 | 2 |
| SORT | 0 dB | 1 | 0 | 0 | 0 | 0 |
| SORT | +5 dB | 2 | 0 | 0 | 0 | 1 |
| CTC-e7 | 全部 | 0 | 0 | 0~1 | 0~1 | 0 |
| CTC-v23 | 全部 | 0 | 0 | 0 | 0 | 0 |

**唤醒词 + 环境噪声（每档 10 条）**

| 模型 | 电平 | Raw | small·OR | tiny·OR |
|---|---:|---:|---:|---:|
| SORT | −5 / 0 / +5 dB | 3 / 4 / 3 | 6 / 5 / 1 | 4 / 4 / 2 |
| CTC-e7 | −5 / 0 / +5 dB | 6 / 4 / 7 | 8 / 5 / 7 | 7 / 3 / 4 |
| CTC-v23 | −5 / 0 / +5 dB | 3 / 3 / 2 | 7 / 6 / 4 | 2 / 4 / 3 |

解读：

1. **TIGER 的收益确实只在竞争说话人场景出现，而且只在低 SIR**：
   −5 dB 时 OR 相对 Raw 提高召回（SORT 8→11、CTC-e7 3→8、CTC-v23 2→4）；
   0 dB 基本持平；+5 dB 反而更差（SORT 14→10、CTC-e7 14→12、CTC-v23 12→10）。
2. **误触发抑制的“空间”很小**：Raw 在 30 条「无唤醒词 + 竞争说话人」上本来就只有
   SORT 5/30、CTC-e7 0/30、CTC-v23 0/30。TIGER 最多把 SORT 的 5 条降到 1 条，
   对另外两个模型无收益可言——这些 KWS 本身就对竞争语音不敏感，
   “TIGER 抑制竞争说话人误唤醒”的前提在本数据上并不成立。
3. **噪声场景是反方向的**：SORT/CTC-v23 在 SNR −5~0 dB 时 OR 触发数明显高于 Raw
   （如 CTC-v23 3/3/2 → 7/6/4）。把「一个人 + 噪声」强行二分，会让两路各自
   更“像人声”，反而更容易过阈值，这是部署风险。

受控集规模很小（每格 10~20 条），以上差异只能作为**方向性证据**，不构成显著性结论。

## 12. 是否推进到全量阶段：已经推进，且证据是“停止”

任务要求「如果结果明显恶化，先审计实现，再决定是否扩大」。执行顺序是：
smoke test（3 正 2 负）→ 21 条真实唤醒 + 全量负样本 → 928 条纯唤醒全量。

审计结论：实现没有错误——长度对齐 100%、重建误差 −128 dB、时间偏移 0 ms、
电平变化 −0.4 dB、两路事件级 OR 与单路一致性可复现。恶化来自模型本身的
**单说话人二分行为**，不是接口或增益 bug。因此在完成全量后，
**不再建议为该方法继续投入**（例如调参、门控、路由策略），理由见 13。

## 13. 结论（任务问题 3~5）

**Q3：TIGER 能否在不显著损害真实唤醒的条件下减少误唤醒？**
不能。928 条真实唤醒上 OR 相对 Raw 净损失 23~34 条（p ≤ 3e-4），
而负样本误触发最多只减少 16 条（SORT 102→86；CTC-e7 14→3 为 −11）。
在“真实唤醒不能退化”的硬约束下，这个方案不合格。

**Q4：双路 OR 相比单路是否有额外收益，增加了多少误触发？**
几乎没有额外收益：928 条上 OR 与较强单路完全相等（897/892/901），
融合来源 100% 集中在同一路；误触发相对单路最多 +1（SORT 85→86）。
OR 只是“自动选择较强路”的一种等价写法，在单人场景下是冗余的；
它在多人重叠场景可能有价值（受控集 −5 dB 提升召回），但绝对量太小、
且被“+5 dB 变差”和“噪声场景变差”抵消。

**Q5：TIGER 是否主要在竞争说话人场景有效？**
是，但只在低 SIR（≤0 dB）且仅对 SORT/CTC-e7 这类对干扰敏感的模型有可见收益；
在 +5 dB、纯噪声、单人场景均无收益甚至有害。由于本项目的负样本在 Raw 下
误触发率本身就很低（SORT 27.5%，CTC 3.8%，CTC-v23 0.27%），
TIGER 想解决的“竞争说话人误唤醒”并不是当前的主要矛盾。

**部署结论**：非因果整段推理 + 至少一个完整片段的缓冲 + 双路 KWS 双倍算力，
端到端延迟无法满足唤醒需求；即使在离线口径下也要 0.27~0.72 RTF（干净基准）。
**不建议在当前产品形态中引入 TIGER。**

## 14. 局限

1. 只有 21 条真实唤醒用于混合语料统计，928 条纯唤醒是近场/正常音量语料，
   不代表远场弱声；受控集每格 10~20 条，只能看方向。
2. 竞争说话人素材来自同一采集域的他人说话，未做说话人标注，
   不能完全排除与唤醒人声的说话人重叠；已通过固定种子与素材 ID 记录保证可复现。
3. 受控集的“噪声”是相位随机化得到的类噪声，不等于真实家电/空调噪声。
4. 所有 RTF 为离线批量或单进程基准，未在目标芯片/端侧实测。
5. 未尝试 TIGER 的流式变体、短窗推理或“只取能量较强一路”的后处理——
   后者按任务要求被明确禁止（不得按能量挑单路）。

