# kws_tiger_eval — TIGER 双路分离 → 双路 KWS → 事件级 OR 融合

验证语音分离能否降低**竞争说话人造成的误唤醒**，同时不显著损害真实关键词召回。
不训练/不改 TIGER、不改 KWS 权重与判决逻辑。

## 模型

| key | 权重 | 参数 | 说明 |
|---|---|---:|---|
| `tiger_small` | `JusperLee/TIGER-speech-small` | 0.82 M | 官方预训练，16 kHz，2 路输出 |
| `tiger_tiny` | `JusperLee/TIGER-speech-tiny` | 见 report | 同上 |

官方实现：`JusperLee/TIGER`（`look2hear.models.TIGER.from_pretrained`）。
**非因果**：整段 STFT + 全频带全帧注意力，必须拿到完整音频才输出，不能当作流式分离。

## 条件

| 条件 | 处理 |
|---|---|
| T0 `raw` | 原始混合音频 → KWS |
| T1/T2 `tiger_small_spk1/spk2` | TIGER-small 两路各自独立过 KWS，状态互不共享 |
| T3 `tiger_small_or` | 两路**事件级 OR** 融合（任一路完整唤醒即触发，500 ms 冷却去重） |
| T4 `tiger_tiny_spk1/spk2`、T5 `tiger_tiny_or` | tiny 同样两路 + OR |

融合只看“事件”，不拼接两路的部分关键词结果，也不按能量挑单路（见 [scripts/fuse.py](scripts/fuse.py)）。

## 环境

```bash
python3 -m venv ~/venvs/tiger
~/venvs/tiger/bin/pip install torch==2.4.1 torchaudio==2.4.1 \
    --index-url https://download.pytorch.org/whl/cpu
~/venvs/tiger/bin/pip install huggingface_hub pyyaml einops "numpy<2" soundfile \
    librosa torch_complex "typeguard<3" rich pytorch-lightning safetensors \
    onnxruntime==1.19.2 matplotlib pandas pytest
```

实际使用的完整依赖见 [scripts/env_setup.sh](scripts/env_setup.sh)。
HuggingFace 不可直连时用镜像：`export HF_ENDPOINT=https://hf-mirror.com`。
权重缓存在 `models/tiger_cache/`（不入库）。

## 运行

```bash
bash kws_tiger_eval/scripts/env_setup.sh                     # 环境 + 权重
python3 kws_tiger_eval/scripts/smoke_test.py --models tiger_small --ids 0,25,121
python3 kws_tiger_eval/scripts/separate_dataset.py --models tiger_small
python3 kws_tiger_eval/scripts/run_dual_kws.py --conditions raw
python3 kws_tiger_eval/scripts/run_dual_kws.py --conditions tiger_small tiger_tiny
python3 kws_tiger_eval/scripts/make_controlled_set.py        # 120 条受控诊断集
python3 kws_tiger_eval/scripts/run_controlled.py
python3 kws_tiger_eval/scripts/analyze_tiger.py
python3 kws_tiger_eval/scripts/make_report.py
python -m pytest kws_tiger_eval/tests -q
```

多进程分片：`--shard K --nshards N`，跑完用 `--merge` 合并。

## 输出

```
data/tiger_separated/<model>/<dataset>/<stem>__spk1.wav, __spk2.wav
data/tiger_controlled/<kind>/*__mix.wav + metadata.csv
kws_tiger_eval/results/separation/<model>__<dataset>.csv
kws_tiger_eval/results/kws/<dataset>/<model>__<cond>[__spk1|__spk2|__or].csv
kws_tiger_eval/results/kws_controlled/
kws_tiger_eval/results/{summary.json,threshold_scan.csv,controlled_summary.csv}
kws_tiger_eval/results/figures/
kws_tiger_eval/reports/report.md
```

## 注意

- 分离输出长度与输入严格一致（`istft(length=nsample)`），时间偏移为 0；
  两路之和 ≈ 输入（掩码实虚部和约束），因此不存在“整体增益漂移”需要额外校准。
- 离线 RTF ≠ 端到端唤醒延迟；非因果模型必须等整段音频结束才能开始分离。
- 受控集的“环境噪声”由负样本 STFT 相位随机化生成，只保留设备域频谱，不含可懂语音。
