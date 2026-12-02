# Work Report — 「小沐小沐」AGC 与 TIGER 双路分离实验

## 1. 交付概览

| 交付物 | 位置 |
|---|---|
| 实验 A（AGC）代码、配置、结果、报告 | `kws_agc_eval/` |
| AGC 报告 | [kws_agc_eval/reports/report.md](../kws_agc_eval/reports/report.md) |
| 实验 B（TIGER）代码、配置、结果、报告 | `kws_tiger_eval/` |
| TIGER 报告 | [kws_tiger_eval/reports/report.md](../kws_tiger_eval/reports/report.md) |
| 两条路线对比与部署建议 | [reports/agc_tiger_comparison.md](agc_tiger_comparison.md) |
| 单元测试 | `kws_agc_eval/tests/`（5 项）、`kws_tiger_eval/tests/`（11 项） |

两条实验线**独立执行**：AGC 与 TIGER 未串联，未叠加语音增强；
未训练/微调模型，未改动 KWS 权重、特征提取与判决逻辑。

## 2. 执行环境与数据

- 服务器：`leiyuxin@125.220.134.27:4090`，144 核 / 503 GB RAM，共享节点（实验期间 load 100±）。
- 仓库根：`~/code/gongniu`；原始音频：`data/raw/kws_dataset`（392）、
  `data/raw/kws_dataset_1016_5`（928），全部 16 kHz 单声道 PCM_16，3 s。
  原始音频已复制到 `/dev/shm/kws_raw` 以规避 19 TB HDD 冷读（0.47 s/条）。
- 基线复核：Raw 条件下 SORT 7/21（FP 102）、CTC-e7 14/21（FP 14）、
  CTC-v23 6/21（FP 1）；928 条上 920 / 926 / 928 —— 与历史结果一致。
- Python 环境：`~/code/gongniu/.venv`（onnxruntime/matplotlib/pytest）与
  `~/venvs/tiger`（torch 2.4.1+cpu、librosa、torch_complex 等）。

## 3. 实验规模

| 项 | 规模 |
|---|---|
| AGC 条件音频 | 6 个处理后条件 × 2 数据集 = 7,920 条 WAV（`raw` 直接读原始目录，不复制） |
| AGC KWS 推理 | 27,720 次（42 个「数据集 × 模型 × 条件」组合） |
| TIGER 分离 | 2,880 条音频 → 5,760 条两路 WAV（small/tiny × 全量 + 受控集） |
| TIGER 全量 KWS 推理 | 27,720 次（42 个组合，含单路与 OR 融合） |
| TIGER 受控集 KWS 推理 | 2,880 次（24 个组合 × 120 条） |
| 合计 KWS 推理 | **58,320 次** |

## 4. 代码组织

```
kws_agc_eval/
├── configs/agc_config.json        条件、数据集、阈值网格
├── scripts/
│   ├── agc2_cli.cpp               WebRTC APM AGC2 C++ CLI（逐 10 ms 帧、参数回读校验）
│   ├── build_agc2.sh              拉取 webrtc-audio-processing 2.1 并编译 CLI
│   ├── process_agc.py             生成条件音频 + 逐帧增益曲线 + 电平统计（断点续跑/并行）
│   ├── run_kws_eval.py            复用 evaluate_kws 批量推理（分片/合并/续跑）
│   ├── analyze_agc.py             指标、Wilson CI、McNemar、阈值扫描、等预算召回、图表
│   ├── make_report.py             报告生成（表格自动化 + conclusion.md 拼接）
│   └── run_all.sh                 一键串起上述步骤
├── tests/test_agc_pipeline.py     5 项：固定增益线性、AGC 输出完整性、逐条复位后输出逐位相同、
│                                  headroom 非法值拒绝、raw 与历史结果回归
└── results/, reports/

kws_tiger_eval/
├── configs/tiger_config.json      模型、数据集、融合规则、受控集、阈值网格
├── scripts/
│   ├── tiger_separator.py         官方 from_pretrained 加载 + 整段分离封装
│   ├── separate_dataset.py        批量分离（分片/合并/续跑）
│   ├── run_dual_kws.py            两路 KWS + 事件级 OR 融合（不重复推理）
│   ├── fuse.py                    融合与阈值等价判决（纯函数，单测覆盖）
│   ├── smoke_test.py              阶段一冒烟（3 正 2 负，输出分数与来源）
│   ├── make_controlled_set.py     120 条受控集（60/30/30，SIR/SNR −5/0/+5，固定种子）
│   ├── run_controlled.py          受控集双路评测 + 聚合（续跑、去重）
│   ├── bench_tiger.py             延迟 / RTF / 峰值内存基准
│   ├── analyze_tiger.py           指标、融合来源、阈值扫描、等预算、受控集图表
│   ├── make_report.py             报告生成
│   ├── prune_controlled.py        受控集重跑前的清理工具
│   └── fix_controlled_sep_csv.py  受控集分离元信息列错位修复工具
├── tests/test_fusion.py           11 项：冷却合并、来源标记、部分关键词不拼接、
│                                  阈值等价判决、受控集元数据/SIR 校验等
└── results/, reports/
```

## 5. 关键结果摘要

| 指标 | Raw | AGC-A2（每条复位） | AGC 连续状态 | TIGER-small OR | TIGER-tiny OR |
|---|---:|---:|---:|---:|---:|
| 928 条纯唤醒 · SORT | 920 | 928 | 928 | 897 | 896 |
| 928 条纯唤醒 · CTC-e7 | 926 | 928 | 928 | 892 | 873 |
| 928 条纯唤醒 · CTC-v23 | 928 | 928 | 928 | 901 | 898 |
| 21 正 · SORT（TP/FP） | 7 / 102 | 12 / 143 | 12 / 143 | 10 / 86 | 9 / 91 |
| 21 正 · CTC-e7（TP/FP） | 14 / 14 | 16 / 14 | 16 / 14 | 13 / 3 | 8 / 4 |
| 21 正 · CTC-v23（TP/FP） | 6 / 1 | 10 / 1 | 10 / 1 | 12 / 0 | 7 / 0 |

- AGC：真实唤醒零破坏（新增漏检 0），弱声漏检被恢复；但固定阈值下 SORT 误触发 +40%，
  且收益与固定 +6 dB 逐样本判决完全等价（差异 0 条）→ 收益来自**静态电平**而非动态增益。
- TIGER：928 条真实唤醒净损失 23~34 条（McNemar p ≤ 3e-4），OR 与较强单路完全相等；
  仅在受控集 −5 dB 竞争说话人条件下有可见召回提升，但 +5 dB 与噪声场景变差。

## 6. 复现步骤

见 [reports/agc_tiger_comparison.md](agc_tiger_comparison.md) 第 6、7 节；
单条调试、批量、断点续跑、分片合并、跨数据集/跨模型 sample ID 配对均已支持。

## 7. 已知问题与限制

1. `kws_dataset` 仅 21 条真实唤醒，1~3 条变化不构成显著泛化结论；928 条语料偏近场。
2. 371 条回采负样本的触发比例**不是** FA/h。
3. 阈值扫描与等预算对比在同一批测试数据上选阈值，属探索性结果。
4. 受控集每格 10~20 条，只能给出方向性证据；噪声由相位随机化生成，非真实家电噪声。
5. 批量耗时在共享节点上受负载影响（TIGER-small RTF 1.83 批量 vs 0.72 干净基准），
   报告已并列标注；离线 RTF 不等于端到端唤醒延迟。
6. 受控集分离元信息 CSV 早期存在列错位（已用 `fix_controlled_sep_csv.py` 修复，
   `run_controlled.py` 已改为固定字段顺序）；该问题不影响音频与 KWS 判定。

## 8. 提交信息

- 分支：`exp/agc-tiger`（基于 `main` @ `1f91048`，未改写 main 历史）
- 主提交：`b585ba0005d58a20c5f45222e5636b0758e98cff`
  （109 个文件，+100,838 行：代码、配置、结果表、图表、报告、单元测试）
- 后续提交：`29aad99`（记录提交 SHA）、`f2101fe`（修正 AGC 音频计数）、
  `eba59a9`（重新生成 AGC 报告，补齐结论章节）
- 已推送到 `origin/exp/agc-tiger`
- 未提交内容：音频（`data/`）、模型权重（`models/`）、第三方源码（`third_party/`）、
  逐帧增益轨迹与分片中间结果（可由脚本重新生成）
