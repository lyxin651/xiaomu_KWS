# kws_agc_eval — WebRTC AGC2 → KWS

在**不训练、不改 KWS 权重、不改判决逻辑**的前提下，评估因果自动增益控制（AGC）对
「小沐小沐」唤醒任务的影响：弱声/远距离是否恢复，误触发是否增加。

## 条件

| 条件 | 处理 |
|---|---|
| A0 `raw` | 原始音频直接进 KWS |
| A1 `gain_p2` | 原始 +2 dB 固定增益（对照：判断 AGC 收益是否只是“音量变大”） |
| A2 `agc_a2` | WebRTC AGC2 温和配置（headroom 8 dB, max_gain 6 dB, 3 dB/s），每条复位 |
| A3 `agc_a3` | WebRTC AGC2 中等配置（headroom 5 dB, max_gain 12 dB, 6 dB/s），每条复位 |
| A2c `agc_a2_cont` | A2 参数但整份数据共用一个 AGC 实例（模拟常开设备状态连续） |
| A4 `agc_a4` | 探索性：A3 参数 + 20 dB/s 收敛速率（检验动态增益真正起作用时的上限） |
| A1b `gain_p6` | 原始 +6 dB 固定增益（对照：AGC 连续状态收敛到 +6 dB 上限时，动态增益是否还有额外价值） |

参数在 [configs/agc_config.json](configs/agc_config.json)。

## AGC 实现

`scripts/agc2_cli.cpp` 直接链接 **webrtc-audio-processing 2.1**（WebRTC APM 的
PulseAudio 打包版，对应上游 `modules/audio_processing/`），只打开
`gain_controller2`（自适应数字增益 + 固定数字增益 + 内置限幅器），
关闭 HPF / NS / AEC / AGC1 / TransientSuppression / 采集电平调整。
逐 10 ms 帧（160 samples @16k）因果处理，不使用任何未来样本。

## 运行

```bash
# 1) 构建 AGC2 CLI（首次；需要 meson/ninja/g++）
bash kws_agc_eval/scripts/build_agc2.sh

# 2) 生成条件音频 + 增益曲线 + 电平统计（断点续跑）
python3 kws_agc_eval/scripts/process_agc.py
python3 kws_agc_eval/scripts/process_agc.py --conditions agc_a2 --limit 5   # 冒烟

# 3) KWS 批量评测（3 模型 × 2 数据集 × 6 条件）
python3 kws_agc_eval/scripts/run_kws_eval.py --dry-run
python3 kws_agc_eval/scripts/run_kws_eval.py

# 4) 汇总 + 图表 + 报告
python3 kws_agc_eval/scripts/analyze_agc.py
python3 kws_agc_eval/scripts/make_report.py

# 5) 测试
python -m pytest kws_agc_eval/tests -q
```

## 输出

```
data/agc/<condition>/<dataset>/*.wav          float32，长度与原始一致
kws_agc_eval/results/kws/<dataset>/<model>__<cond>.csv
kws_agc_eval/results/kws_frames/…npz          逐帧分数（阈值扫描用）
kws_agc_eval/results/audio_stats/*.csv        逐条 RMS/峰值/削波/增益
kws_agc_eval/results/gain_traces/<cond>/<ds>/<id>.csv   逐帧增益曲线
kws_agc_eval/results/summary.json
kws_agc_eval/results/threshold_scan.csv
kws_agc_eval/results/figures/
kws_agc_eval/reports/report.md
```

## 复用与依赖

KWS 推理完全复用 `kws_enhancer_comparison/scripts/evaluate_kws.py`
（30 ms chunk、逐样本复位、SORT 0.84 连续 3 帧、CTC -0.10、500 ms 冷却）。
新增依赖只有 WebRTC APM（C++ 静态库，按需构建）与 matplotlib（出图）。

## 注意

- 371 条回采负样本的触发比例**不是** FA/h。
- 阈值扫描/预算对齐是在同一批测试数据上做的探索性分析，不构成独立验证。
- 正样本规模：`kws_dataset` 21 条、`kws_dataset_1016_5` 928 条。
