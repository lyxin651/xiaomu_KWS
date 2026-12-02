#!/usr/bin/env python3
"""TIGER 官方模型加载与整段分离封装。

严格使用官方实现：`look2hear.models.TIGER.from_pretrained(repo_id)`，
不重写网络、不改权重、不做自定义前处理（官方 inference_speech.py 也不做
输入归一化，模型内部 GlobLN 自带归一化）。

模型特性（源码 + 权重配置核实，见 reports/report.md 的审计小节）：
  * 输入 [B, C, T]，16 kHz，整段 STFT（win/stride 来自权重配置，
    TIGER-small 为 640/160 → 40 ms 窗、10 ms 帧移）
  * 输出 [B, num_sources, T]，长度与输入完全一致（istft 指定 length=nsample）
  * 频带拆分 + 多尺度卷积 + 全频带全帧注意力（F^3A）→ **非因果**，需要整段音频
  * 掩码实时/虚部之和约束为 1，两路输出之和 ≈ 输入（能量守恒）
"""
import os
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def load_model(repo_id, cache_dir, repo_dir, device='cpu'):
    repo_dir = Path(repo_dir)
    if str(repo_dir) not in sys.path:
        sys.path.insert(0, str(repo_dir))
    os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')
    import look2hear.models  # noqa: E402

    model = look2hear.models.TIGER.from_pretrained(str(repo_id),
                                                  cache_dir=str(cache_dir))
    model.to(device).eval()
    return model


def model_info(model):
    n_params = sum(p.numel() for p in model.parameters())
    return {'n_params': int(n_params),
            'n_params_million': round(n_params / 1e6, 4),
            'sample_rate': int(model.sample_rate),
            'win': int(model.win), 'stride': int(model.stride),
            'num_sources': int(model.num_output),
            'receptive_context_sec': None,  # 整段注意力，无固定感受野上界
            'causal': False}


@torch.no_grad()
def separate_array(model, wav, device='cpu'):
    """wav: np.float32 [T] @16k → (spk1, spk2) 均为 [T]。"""
    x = torch.from_numpy(np.asarray(wav, dtype=np.float32)).to(device)
    if x.ndim == 1:
        x = x.unsqueeze(0)
    out = model(x.unsqueeze(0))          # [1, num_spk, T]
    out = out.squeeze(0).cpu().numpy()   # [num_spk, T]
    return out


def separate_file(model, wav_path, out_dir, stem, device='cpu', write_wav=True):
    """分离单个文件，返回 (元信息, 两路数组)。"""
    import time
    wav, sr = sf.read(str(wav_path), dtype='float32', always_2d=False)
    if wav.ndim > 1:
        wav = wav[:, 0]
    if sr != 16000:
        raise ValueError(f'{wav_path}: sample_rate={sr} != 16000，拒绝静默重采样')
    t0 = time.perf_counter()
    est = separate_array(model, wav, device=device)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    out_dir = Path(out_dir)
    if write_wav:
        out_dir.mkdir(parents=True, exist_ok=True)
        for i in range(est.shape[0]):
            sf.write(str(out_dir / f'{stem}__spk{i + 1}.wav'),
                     est[i].astype(np.float32), 16000, subtype='FLOAT')
    meta = {
        'stem': stem,
        'n_samples_in': int(len(wav)),
        'n_samples_out': int(est.shape[1]),
        'length_match': int(est.shape[1] == len(wav)),
        'num_sources': int(est.shape[0]),
        'latency_ms': round(latency_ms, 2),
        'rtf': round(latency_ms / 1000.0 / (len(wav) / 16000.0), 4),
        'rms_in_dbfs': round(float(20 * np.log10(np.sqrt(np.mean(wav ** 2)) + 1e-12)), 2),
        'peak_in_dbfs': round(float(20 * np.log10(np.max(np.abs(wav)) + 1e-12)), 2),
    }
    for i in range(est.shape[0]):
        y = est[i]
        meta[f'spk{i + 1}_rms_dbfs'] = round(
            float(20 * np.log10(np.sqrt(np.mean(y ** 2)) + 1e-12)), 2)
        meta[f'spk{i + 1}_peak_dbfs'] = round(
            float(20 * np.log10(np.max(np.abs(y)) + 1e-12)), 2)
        meta[f'spk{i + 1}_clip_ratio'] = round(float(np.mean(np.abs(y) >= 0.999)), 6)
    # 两路之和应 ≈ 输入（掩码和约束为 1）
    recon = est.sum(axis=0)
    meta['recon_err_db'] = round(float(
        10 * np.log10(np.mean((recon - wav) ** 2) + 1e-18)
        - 10 * np.log10(np.mean(wav ** 2) + 1e-18)), 2)
    return meta, est
