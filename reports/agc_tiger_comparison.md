# AGC 与 TIGER 双路分离：对「小沐小沐」唤醒任务的技术对比与部署建议

> 两条实验线独立执行，未串联（AGC 与 TIGER 未联合、未叠加语音增强）。
> 未训练/微调任何模型，未修改 KWS 权重、特征提取与判决逻辑。
> 明细见 [kws_agc_eval/reports/report.md](../kws_agc_eval/reports/report.md) 与
> [kws_tiger_eval/reports/report.md](../kws_tiger_eval/reports/report.md)。

## 1. 结论速览

| 问题 | 结论 |
|---|---|
| AGC 是否比 Raw 更适合当前任务 | **有条件地更好**：能恢复弱声漏检（928 条上 SORT 920→928），且不破坏任何真实唤醒；但固定阈值下 SORT 误触发 102→143，必须同步重标阈值才成立 |
| AGC 的收益来自固定音量还是动态增益 | **来自固定音量**。指定参数下的 AGC2 在 3 s 片段上几乎不收敛（增益中位 0~1.5 dB），其效果与固定 +6 dB 逐样本判决完全等价（差异 0 条） |
| TIGER 能否在不显著损害真实唤醒的前提下减少误唤醒 | **不能**。928 条真实唤醒上 OR 净损失 23~34 条（p ≤ 3e-4），负样本误触发最多只降 16 条 |
| 双路 OR 相比单路是否额外收益、增加多少误触发 | **几乎无额外收益**：928 条上 OR 与较强单路完全相等（897/892/901），误触发相对单路最多 +1 |
| TIGER 是否主要在竞争说话人场景有效 | **是，但只在低 SIR**（−5 dB 时 SORT 8→11、CTC-e7 3→8），0 dB 持平，+5 dB 与噪声场景反而变差；而本数据的竞争说话人误触发本来就极低，收益空间很小 |
| 是否值得继续投入（性能/成本/延迟） | **AGC**：值得，但应改为「固定数字增益 + 阈值重标」，并保留 AGC2 作为多机型自动标定的备选；**TIGER**：不值得，非因果整段推理、双路 KWS 双倍算力、真实唤醒显著退化 |

## 2. AGC（实验 A）

### 2.1 实现与协议

- 使用 **WebRTC APM 2.1（`webrtc-audio-processing`，PulseAudio 打包版）** 的
  `GainController2`，自写 C++ CLI 直接链接官方静态库，未用任何 RMS 归一化近似。
- 只开 AGC2（自适应数字增益 + 固定数字增益 + 内置限幅器），
  HPF / NS / AEC / AGC1 / 瞬态抑制 / 采集电平调整全部关闭。
- 逐 10 ms 帧（160 samples @16 k）因果处理，参数用 `GetConfig()` 回读校验
  （`ApplyConfig` 在 2.x 返回 void，无法用返回值判断）；不一致则拒绝运行。
- 每条音频复位 AGC 状态；另设 `agc_a2_cont`（整份数据共用一个 APM 实例）
  对照“设备常开”的连续状态。
- KWS 推理协议不变：30 ms chunk、逐条复位、SORT 0.84 连续 3 帧、
  CTC-e7/v23 −0.10、500 ms 冷却。

### 2.2 关键结果

在 3 s 远场片段上，AGC2 的实际增益远小于名义上限：

| 条件 | 整条增益中位（回采集 / 928 集） | 增益 P95 | 说明 |
|---|---:|---:|---|
| A2 温和（3 dB/s，max 6 dB） | 0.00 / +0.74 dB | 1.6 / 1.2 dB | 3 s 内只爬 1~2 dB |
| A3 中等（6 dB/s，max 12 dB） | 0.00 / +1.55 dB | 3.3 / 2.6 dB | 仍远未到位 |
| A2 连续状态 | +6.00 dB | +6.00 dB | 跨文件累积顶到上限 |
| A4 快收敛（20 dB/s，探索） | 0.00 / +6.30 dB | 7.0 / 9.0 dB | 放开速率才真正起作用 |

原因在源码：自适应增益只在 VAD 置信语音帧上按 `max_gain_change_db_per_second`
限速上升，3 s 片段内可靠语音帧有限；噪声门限（`max_output_noise_level_dbfs=-50`）
不是当前瓶颈（−70/−30/−20 dBFS 探测结果完全一致）。

唤醒与误触发（默认阈值）：

| 数据集 | 模型 | Raw | A2 温和 | A3 中等 | A2 连续 | +6 dB 固定 |
|---|---|---|---|---|---|---|
| kws_dataset（21 正） | SORT | 7 TP / 102 FP | 12 / 143 | 10 / 106 | 12 / 143 | 12 / 143 |
| | CTC-e7 | 14 / 14 | 16 / 14 | 14 / 13 | 16 / 14 | 16 / 14 |
| | CTC-v23 | 6 / 1 | 10 / 1 | 7 / 1 | 10 / 1 | 10 / 1 |
| 1016_5（928 正） | SORT | 920 | **928** | 921 | **928** | **928** |
| | CTC-e7 | 926 | **928** | 926 | **928** | **928** |
| | CTC-v23 | 928 | 928 | 928 | 928 | 928 |

- **真实唤醒零破坏**：所有 AGC 条件下新增漏检均为 0；928 条上 SORT 的 8 条漏检被
  全部恢复（McNemar p=0.0078），CTC-e7 的 2 条也全部恢复。
- **误触发上升**：SORT 在 A2 下 102→143（+40%），是其“语音帧被抬到 +6 dB”的直接后果。
- **相同误触发预算下仍有优势**（探索性，阈值在同一批数据上重选）：
  SORT 57.1% @ FP=87（Raw 33.3% @ FP=67）；固定 +6 dB 为 57.1% @ FP=46，更优。

### 2.3 收益归因：是“音量”不是“动态增益”

三条独立证据：

1. **逐样本判决完全重合**：A2（中位增益 0 dB、语音帧最高 +6 dB）与固定 +6 dB
   在 6 个「模型 × 数据集」组合上逐样本判决差异为 **0 条**；
   而 +2 dB 只能恢复 3~4 条，说明起作用的是“能否把语音帧抬到 +6 dB 附近”。
2. **连续状态 AGC ≈ 固定 +6 dB**：A2c 输出增益恒为 +6.00 dB，结果与 +6 dB 完全相同。
3. **等预算 ROC 一致**：重扫阈值后，固定 +6 dB 的 ROC 与 AGC 相同或更优
   （SORT 57.1% @ FP=46 vs AGC 57.1% @ FP=87）。

结论：本数据集的电平分布很窄（输入 RMS 中位 −50.9 / −52.0 dBFS，峰值普遍低于 −23 dBFS），
没有需要压制的强声，AGC2 “对弱声多给、对强声少给”的能力没有被用上；
它的贡献等价于一个静态 +6 dB，且因为 3 s 爬升限制反而少赚了增益。

### 2.4 成本

- 单线程 **28~32 µs / 10 ms 帧**，离线 RTF ≈ **0.003**（相对 KWS 推理可忽略）。
- 逐帧因果，不引入额外缓冲，**不增加端到端唤醒延迟**。
- 无模型权重、无额外内存占用。

## 3. TIGER（实验 B）

### 3.1 复现审计要点

- 官方 `JusperLee/TIGER`（MIT），commit `9f18d4a`；权重 `TIGER-speech-small`（0.82 M / 3.29 MB）
  与 `-tiny`（0.10 M / 0.41 MB），16 kHz，输出 2 路，长度逐样本对齐，重建误差 −128 dB。
- **非因果整段模型**：整段 STFT（win 640 / stride 160）+ 全频带、全帧自注意力
  （`attn_mat` 为 `[T,T]`，无 causal mask），必须拿到完整音频才输出。
  本报告所有 RTF 均为离线口径，**不能**当作端到端唤醒延迟。
- 无外部归一化、无时间偏移、无明显增益漂移（主导路电平中位 −0.36/−0.56 dB）。

### 3.2 关键结果

| 数据集 | 模型 | Raw | small·OR | tiny·OR | OR 相对 Raw |
|---|---|---|---|---|---|
| kws_dataset（21 正 / 371 负） | SORT | 7 / 102 | 10 / 86 | 9 / 91 | 召回 +3，误触发 −16 |
| | CTC-e7 | 14 / 14 | 13 / 3 | 8 / 4 | 召回 −1，误触发 −11 |
| | CTC-v23 | 6 / 1 | 12 / 0 | 7 / 0 | 召回 +6，误触发 −1 |
| 1016_5（928 正） | SORT | 920 | 897 | 896 | **−23**（p=2.9e-4） |
| | CTC-e7 | 926 | 892 | 873 | **−34 / −53** |
| | CTC-v23 | 928 | 901 | 898 | **−27 / −30** |

- 928 条真实唤醒上的退化是**内容破坏**：smoke test 中 id=25 的 spk2 帧分数只有 0.327
  （Raw 0.967）。单说话人音频被强行二分，关键词被削弱。
- OR 融合来源 100% 集中在同一路（1016_5：small 全部来自 spk2，tiny 全部来自 spk1），
  因此 OR 相对单路增益为 0，误触发相对单路最多 +1。
- 受控集（120 条）：低 SIR（−5 dB）时 OR 提升召回（SORT 8→11、CTC-e7 3→8、CTC-v23 2→4），
  0 dB 持平，+5 dB 与纯噪声场景变差；「无唤醒词 + 竞争说话人」的 Raw 误触发本来只有
  SORT 5/30、CTC 0/30、CTC-v23 0/30，可抑制空间极小。

### 3.3 成本与部署限制

| 模型 | 参数量 | 单条 3 s p50 | RTF | 峰值 RSS | 批量分片 RTF |
|---|---:|---:|---:|---:|---:|
| TIGER-small | 0.82 M | 2.15 s | 0.72 | 983 MB | 1.83 |
| TIGER-tiny | 0.10 M | 0.80 s | 0.27 | 568 MB | 0.52 |

- 至少需缓冲 1 个完整片段（本实验 3 s）才能开始分离，再加分离耗时与**双路 KWS**
  推理（算力 ×2），端到端延迟与功耗都无法接受。
- 注意力为 `T×T`，长音频的算力/内存按帧数平方增长。

## 4. 两条路线的收益 / 代价对照

| 维度 | AGC（WebRTC AGC2） | TIGER（双路分离 + OR） |
|---|---|---|
| 真实唤醒召回（928 条） | 920→928（+8，0 破坏） | 920→897（−23，显著退化） |
| 回采负样本触发率（SORT） | 27.5%→38.5%（变差） | 27.5%→23.2%（略好） |
| 是否需要重标阈值 | **需要**（否则误触发 +40%） | 需要，但重标后召回仍低于 Raw |
| 因果性 | 因果，逐帧，无额外延迟 | 非因果，整段，延迟 = 片段长度 + 分离耗时 |
| CPU 开销 | RTF ≈ 0.003 | RTF 0.27~0.72（干净基准，单进程） |
| 内存 | 可忽略 | 0.6~1.0 GB（含 PyTorch 运行时） |
| 额外 KWS 推理 | 无 | ×2（两路） |
| 工程复杂度 | 低（一个 C++ CLI / 现有 APM） | 高（模型部署、双路流、融合与冷却） |
| 适用场景 | 多机型/多档增益的自动电平标定；弱声唤醒 | 多人重叠、且分离模型对单说话人“不拆分”时才有价值 |

## 5. 部署建议

1. **先做 AGC 的“简化版”**：线上直接加固定数字增益（+6 dB 量级）+ 重标阈值。
   它与 AGC2 在本数据上等效，零延迟、零算力，风险可控。
   若担心不同机型/增益档位差异，再用 AGC2 做**自动电平标定**（离线标定一次即可，
   不必在端侧常开）。
2. **阈值必须同步重标**：AGC/固定增益会把 SORT 的误触发推高 40%，只报召回会误导。
3. **TIGER 不建议引入**：在“真实唤醒不能退化”的硬约束下不合格；
   其潜在价值（竞争说话人抑制）在本数据的 Raw 误触发分布里几乎没有发挥空间。
   若未来确有强干扰场景，应优先考虑**因果、短上下文**的分离/降噪，
   并要求“单说话人不拆分”的行为约束（例如按说话人数量自适应跳过分离）。
4. 两条路线都未与其他前端（NS/AEC/增强）联合评估，联合收益需另行实验。

## 6. 运行命令与环境

```bash
# ---- 实验 A：AGC ----
bash kws_agc_eval/scripts/build_agc2.sh                  # 构建 agc2_cli（meson/ninja/g++）
python3 kws_agc_eval/scripts/process_agc.py              # 生成 7 个条件音频 + 增益曲线
python3 kws_agc_eval/scripts/run_kws_eval.py             # 3 模型 × 2 数据集 × 7 条件
python3 kws_agc_eval/scripts/analyze_agc.py              # 汇总/阈值扫描/图表
python3 kws_agc_eval/scripts/make_report.py              # reports/report.md
python3 -m pytest kws_agc_eval/tests -q

# ---- 实验 B：TIGER ----
bash kws_tiger_eval/scripts/env_setup.sh                 # venv + 依赖 + 权重
python3 kws_tiger_eval/scripts/smoke_test.py --models tiger_small --ids 0,25,121
python3 kws_tiger_eval/scripts/separate_dataset.py       # 两路分离（支持 --shard/--nshards）
python3 kws_tiger_eval/scripts/separate_dataset.py --merge
python3 kws_tiger_eval/scripts/run_dual_kws.py           # raw / 两路 / OR
python3 kws_tiger_eval/scripts/make_controlled_set.py    # 120 条受控诊断集
python3 kws_tiger_eval/scripts/run_controlled.py
python3 kws_tiger_eval/scripts/bench_tiger.py            # 延迟/内存基准
python3 kws_tiger_eval/scripts/analyze_tiger.py
python3 kws_tiger_eval/scripts/make_report.py
python3 -m pytest kws_tiger_eval/tests -q
```

依赖：

- AGC：C++ 工具链（meson / ninja / g++）、`webrtc-audio-processing` 2.1（源码编译静态库）、
  Python `soundfile / numpy / matplotlib / onnxruntime / pytest`。
- TIGER：Python 3.10 + `torch 2.4.1+cpu / torchaudio / librosa / torch_complex /
  typeguard<3 / rich / pytorch-lightning / safetensors / huggingface_hub /
  onnxruntime 1.19.2 / soundfile / matplotlib / pandas / pytest`。
  HuggingFace 不可直连时设 `HF_ENDPOINT=https://hf-mirror.com`。

模型与数据来源：

- KWS：仓库 `deploy/deploy_sort`、`deploy/deploy_ctc`（未改动）。
- TIGER：`JusperLee/TIGER-speech-small`、`JusperLee/TIGER-speech-tiny`（MIT），
  缓存在 `models/tiger_cache/`，**不入库**。
- 音频：服务器 `~/code/gongniu/data/raw/kws_dataset`（392 条）与
  `data/raw/kws_dataset_1016_5`（928 条），全部 16 kHz 单声道；
  分离输出保留在 `data/tiger_separated/`，受控集在 `data/tiger_controlled/`，**均不入库**。

## 7. 复现注意事项

1. **时间对齐**：TIGER 输出与输入逐样本对齐（`istft(length=n)`），KWS 触发时刻中位变化 0 ms；
   若自实现分离，务必检查长度与相位对齐，否则召回会被时间错位掩盖。
2. **不要用原始 RMS 校准分离输出**：主导路电平只降 0.4~0.6 dB，掉点是内容破坏；
   按条做 RMS 校准会引入不可部署的处理。
3. **AGC 参数必须回读校验**：`ApplyConfig` 在 2.x 返回 void，参数是否生效要读 `GetConfig()`。
4. **批量耗时受共享节点负载影响很大**：批量分片 RTF 1.83（small）与干净基准 0.72 差 2.5×，
   报告需注明测量条件；离线 RTF 不等于端到端延迟。
5. **阈值扫描/等预算对比是探索性的**：同一批测试数据上选阈值，不构成独立验证。
6. **负样本触发率 ≠ FA/h**：371 条是历史误唤醒回采，不能换算成每小时误唤醒次数。
