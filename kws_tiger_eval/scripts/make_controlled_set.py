#!/usr/bin/env python3
"""构造受控双说话人 / 噪声诊断集（约 120 条），用于验证 TIGER 的适用条件。

三类：
  wake_competing       60 条：真实唤醒词 + 竞争说话人（SIR -5 / 0 / +5 dB）
  nowake_competing     30 条：非唤醒语音 + 竞争说话人（同上）
  wake_noise           30 条：真实唤醒词 + 环境噪声（SNR -5 / 0 / +5 dB）

素材：
  * 唤醒词：kws_dataset 的 21 条真实唤醒 + kws_dataset_1016_5 中电平分层的样本
  * 竞争说话人：kws_dataset 中三个 KWS 在默认阈值下均未触发的负样本（同采集域他人说话）
  * 环境噪声：对负样本做 STFT 相位随机化生成（保留设备域频谱、破坏可懂度），
    避免把「另一段可懂语音」当作噪声
混合方式：整段对齐叠加。竞争语音在 3 s 内连续，唤醒词区间必然被覆盖。

所有选择使用固定随机种子，输出 metadata.csv 记录素材 ID / SIR / 种子，
便于复现与说话人泄漏检查（唤醒素材与竞争素材来自不同录音，不做交叉配对）。

用法：
  python3 kws_tiger_eval/scripts/make_controlled_set.py
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CFG_PATH = ROOT / 'kws_tiger_eval' / 'configs' / 'tiger_config.json'
SR = 16000
FIELDS = ['clip_id', 'kind', 'sir_db', 'wake_id', 'wake_src', 'competing_id',
          'noise_src', 'seed', 'mix_rms_dbfs', 'mix_peak_dbfs', 'scale_applied',
          'wake_rms_dbfs', 'interf_rms_dbfs', 'interf_gain_db',
          'achieved_sir_db']


def load_cfg():
    with open(CFG_PATH, encoding='utf-8') as f:
        return json.load(f)


def rms(x):
    return float(np.sqrt(np.mean(np.square(x)) + 1e-20))


def dbfs(x):
    return 20 * np.log10(max(rms(x), 1e-10))


def read(path):
    x, sr = sf.read(str(path), dtype='float32')
    if sr != SR:
        raise SystemExit(f'{path}: sr={sr}')
    return x[:, 0] if x.ndim > 1 else x


def phase_randomize(x, rng, n_fft=512, hop=128):
    """STFT 幅度保留 + 相位均匀随机 → 同频谱包络的类噪声信号。"""
    win = np.hanning(n_fft).astype(np.float32)
    n_frames = 1 + max(0, (len(x) - n_fft) // hop)
    out = np.zeros(len(x), dtype=np.float32)
    norm = np.zeros(len(x), dtype=np.float32)
    for i in range(n_frames):
        s = i * hop
        seg = x[s:s + n_fft]
        if len(seg) < n_fft:
            break
        spec = np.fft.rfft(seg * win)
        mag = np.abs(spec)
        ph = rng.uniform(0, 2 * np.pi, len(spec))
        rec = np.fft.irfft(mag * np.exp(1j * ph), n=n_fft).astype(np.float32)
        out[s:s + n_fft] += rec * win
        norm[s:s + n_fft] += win ** 2
    nz = norm > 1e-8
    out[nz] /= norm[nz]
    return out


def mix_at(primary, interf, level_db):
    """按 level_db 设定「主信号 / 干扰」的 RMS 比，共同缩放避免削波。

    返回 (mix, 干扰增益, 公共缩放, 缩放后干扰 RMS dBFS, 实际达到的比值)。
    """
    g = rms(primary) / (10 ** (level_db / 20.0)) / max(rms(interf), 1e-10)
    mix = primary + g * interf
    peak = float(np.max(np.abs(mix)))
    scale = 1.0
    if peak > 0.98:            # 等比缩放，保持比例不变
        scale = 0.98 / peak
        mix = mix * scale
    interf_after = dbfs(g * interf)
    achieved = dbfs(primary) - interf_after
    return mix.astype(np.float32), float(g * scale), scale, interf_after, achieved


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args()
    cfg = load_cfg()
    cc = cfg['controlled_set']
    seed = cc['seed']
    rng = np.random.default_rng(seed)

    ds_survey = next(d for d in cfg['datasets'] if d['name'] == 'kws_dataset')
    ds_pure = next(d for d in cfg['datasets'] if d['name'] == 'kws_dataset_1016_5')
    pos_ids = ds_survey['positive_ids']

    # 竞争说话人池：三模型在默认阈值下均未触发的负样本（避免把“会触发”的负样本当干扰源）
    trig = set()
    for model in cfg['models']:
        p = ROOT / 'kws_tiger_eval' / 'results' / 'kws' / 'kws_dataset' / f'{model}__raw.csv'
        if not p.exists():
            raise SystemExit(f'缺少 {p}：先跑 run_dual_kws.py（raw 条件）')
        with open(p, newline='', encoding='utf-8') as f:
            for r in csv.DictReader(f):
                if r.get('status') == 'ok' and int(r.get('triggered') or 0) == 1:
                    trig.add(int(r['sample_id']))
    neg_paths = []
    raw_dir_survey = ROOT / ds_survey['raw_dir']
    for p in sorted(raw_dir_survey.glob('*.wav')):
        sid = int(p.stem.split('-')[-1])
        if sid in set(pos_ids) or sid in trig:
            continue
        try:
            if sf.info(str(p)).frames < SR * 2:
                continue
        except Exception:
            continue
        neg_paths.append((sid, p))
    if len(neg_paths) < 40:
        raise SystemExit(f'可用竞争说话人素材不足: {len(neg_paths)}')

    pure_dir = ROOT / ds_pure['raw_dir']
    pure_paths = sorted(pure_dir.glob('*.wav'))
    pure_sel = [pure_paths[i] for i in
                rng.choice(len(pure_paths), size=min(60, len(pure_paths)),
                           replace=False)]

    out_root = ROOT / cc['out_dir']
    kinds = {
        'wake_competing': cc['n_wake_plus_competing'],
        'nowake_competing': cc['n_nowake_plus_competing'],
        'wake_noise': cc['n_wake_plus_noise'],
    }
    sir_levels = cc['sir_db']
    snr_levels = cc['snr_db']

    rows = []
    for kind, n in kinds.items():
        out_dir = out_root / kind
        out_dir.mkdir(parents=True, exist_ok=True)
        for i in range(n):
            clip_id = f'{kind}_{i:03d}'
            wake_src = wake_id = ''
            noise_src = ''
            if kind == 'nowake_competing':
                primary_id, primary_path = neg_paths[rng.integers(len(neg_paths))]
                primary = read(primary_path)
                primary_src = f'kws_dataset/c100-01-{primary_id}.wav'
            elif kind == 'wake_competing':
                if i % 2 == 0:
                    wid = pos_ids[i % len(pos_ids)]
                    primary_path = raw_dir_survey / f'c100-01-{wid}.wav'
                    primary_id = wid
                    primary_src = f'kws_dataset/c100-01-{wid}.wav'
                else:
                    primary_path = pure_sel[i % len(pure_sel)]
                    primary_id = int(primary_path.stem.split('-')[-1].split('_')[0])
                    primary_src = f'kws_dataset_1016_5/{primary_path.name}'
                primary = read(primary_path)
                wake_id, wake_src = primary_id, primary_src
            else:  # wake_noise
                wid = pos_ids[i % len(pos_ids)]
                primary_path = raw_dir_survey / f'c100-01-{wid}.wav'
                primary_id = wid
                primary_src = f'kws_dataset/c100-01-{wid}.wav'
                primary = read(primary_path)
                wake_id, wake_src = primary_id, primary_src

            if kind == 'wake_noise':
                nid, npath = neg_paths[rng.integers(len(neg_paths))]
                interfer = phase_randomize(read(npath), rng)
                noise_src = f'phase_randomized(kws_dataset/c100-01-{nid}.wav)'
                interf_id = ''
                level = float(snr_levels[i % len(snr_levels)])
            else:
                if kind == 'nowake_competing':
                    choices = [p for p in neg_paths if p[0] != primary_id]
                else:
                    choices = [p for p in neg_paths
                               if p[0] != primary_id and p[0] not in set(pos_ids)]
                iid, ipath = choices[rng.integers(len(choices))]
                interfer = read(ipath)
                interf_id = iid
                level = float(sir_levels[i % len(sir_levels)])

            L = min(len(primary), len(interfer))
            mix, gain, scale, interf_after, achieved = mix_at(primary[:L], interfer[:L], level)
            sf.write(str(out_dir / f'{clip_id}__mix.wav'), mix, SR, subtype='FLOAT')
            rows.append({
                'clip_id': clip_id, 'kind': kind, 'sir_db': level,
                'wake_id': wake_id, 'wake_src': wake_src,
                'competing_id': interf_id, 'noise_src': noise_src,
                'seed': seed, 'mix_rms_dbfs': round(dbfs(mix), 2),
                'mix_peak_dbfs': round(20 * np.log10(np.max(np.abs(mix)) + 1e-10), 2),
                'scale_applied': round(scale, 4),
                'wake_rms_dbfs': round(dbfs(primary[:L]), 2),
                'interf_rms_dbfs': round(interf_after, 2),
                'interf_gain_db': round(20 * np.log10(max(gain, 1e-10)), 2),
                'achieved_sir_db': round(achieved, 3),
            })
    meta_path = out_root / 'metadata.csv'
    with open(meta_path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f'[done] {len(rows)} 条 -> {out_root}（metadata: {meta_path.name}）')
    print('按类别:', {k: sum(1 for r in rows if r['kind'] == k) for k in kinds})


if __name__ == '__main__':
    main()
