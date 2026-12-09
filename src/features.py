"""음성 특징 추출. 노트북이 이 파일의 정의만 쓴다(단일 정의).

입력 조건 4가지를 같은 함수로 만든다.
- full:      녹음 전체
- speech:    VAD가 말소리로 잡은 구간만 이어 붙인 신호
- nonspeech: VAD가 말소리가 아니라고 본 구간만 이어 붙인 신호
- first1s:   녹음 첫 1초

특징 묶음
- mel:   로그 멜 스펙트로그램에서 뽑은 MFCC 13개의 평균과 표준편차(26)
- f0:    Praat(parselmouth) 기반 F0 통계 · jitter · shimmer · HNR(7)
- pause: VAD 시간 정보로 계산한 쉼 · 발화 통계(5). full 조건에서만 의미가 있다
"""
from __future__ import annotations

import numpy as np
import librosa
import parselmouth
from parselmouth.praat import call

SR = 16000
HOP = 160            # 10 ms
N_FFT = 512          # 32 ms
N_MELS = 40
N_MFCC = 13
MIN_LEN = SR // 4    # 0.25 s 보다 짧은 신호는 특징을 NaN으로 둔다


def load(path: str, sr: int = SR) -> np.ndarray:
    y, _ = librosa.load(path, sr=sr, mono=True)
    return y.astype(np.float32)


# ── VAD ──────────────────────────────────────────────────────────────
def _merge(intervals, min_gap, min_len):
    """가까운 구간을 합치고 너무 짧은 구간을 버린다(초 단위)."""
    out = []
    for s, e in intervals:
        if out and s - out[-1][1] < min_gap:
            out[-1][1] = e
        else:
            out.append([s, e])
    return [(s, e) for s, e in out if e - s >= min_len]


def vad_energy(y: np.ndarray, sr: int = SR, margin_db: float = 15.0):
    """에너지 기반 VAD. silero를 못 쓸 때의 대체 수단.
    프레임 RMS가 잡음 바닥(하위 10% 분위) + margin_db 보다 크면 말소리로 본다."""
    rms = librosa.feature.rms(y=y, frame_length=N_FFT, hop_length=HOP)[0]
    db = 20 * np.log10(rms + 1e-10)
    thr = np.percentile(db, 10) + margin_db
    on = db > thr
    t = librosa.frames_to_time(np.arange(len(on)), sr=sr, hop_length=HOP)
    iv, start = [], None
    for i, v in enumerate(on):
        if v and start is None:
            start = t[i]
        if not v and start is not None:
            iv.append((start, t[i])); start = None
    if start is not None:
        iv.append((start, len(y) / sr))
    return _merge(iv, min_gap=0.2, min_len=0.1)


_SILERO = None


def vad_silero(y: np.ndarray, sr: int = SR):
    """Silero VAD(pip 패키지 silero-vad). 논문(Jouaiti & Ma 2026)과 같은 계열."""
    global _SILERO
    import torch
    from silero_vad import load_silero_vad, get_speech_timestamps
    if _SILERO is None:
        _SILERO = load_silero_vad()
    ts = get_speech_timestamps(torch.from_numpy(y), _SILERO, sampling_rate=sr,
                               return_seconds=True)
    return _merge([(d["start"], d["end"]) for d in ts], min_gap=0.2, min_len=0.1)


def speech_intervals(y: np.ndarray, sr: int = SR, backend: str = "silero"):
    if backend == "silero":
        try:
            return vad_silero(y, sr), "silero"
        except Exception:
            pass
    return vad_energy(y, sr), "energy"


def complement(intervals, total):
    out, cur = [], 0.0
    for s, e in intervals:
        if s > cur:
            out.append((cur, s))
        cur = max(cur, e)
    if cur < total:
        out.append((cur, total))
    return out


def concat(y, intervals, sr=SR):
    parts = [y[int(s * sr):int(e * sr)] for s, e in intervals]
    parts = [p for p in parts if len(p)]
    return np.concatenate(parts) if parts else np.zeros(0, dtype=y.dtype)


def make_conditions(y, intervals, sr=SR):
    total = len(y) / sr
    return {
        "full": y,
        "speech": concat(y, intervals, sr),
        "nonspeech": concat(y, complement(intervals, total), sr),
        "first1s": y[:sr],
    }


# ── 특징 묶음 ─────────────────────────────────────────────────────────
MEL_NAMES = [f"mfcc{i}_mean" for i in range(N_MFCC)] + [f"mfcc{i}_std" for i in range(N_MFCC)]
F0_NAMES = ["f0_mean_st", "f0_std_st", "f0_range_st", "voiced_frac",
            "jitter_local", "shimmer_local", "hnr_db"]
PAUSE_NAMES = ["pause_ratio", "pauses_per_min", "pause_mean_s",
               "speech_run_mean_s", "speech_runs_per_s"]


def mel_feats(y, sr=SR):
    if len(y) < MIN_LEN:
        return dict.fromkeys(MEL_NAMES, np.nan)
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS)
    m = librosa.feature.mfcc(S=librosa.power_to_db(S + 1e-10), n_mfcc=N_MFCC)
    vals = list(m.mean(1)) + list(m.std(1))
    return dict(zip(MEL_NAMES, map(float, vals)))


def f0_feats(y, sr=SR, fmin=60, fmax=500):
    out = dict.fromkeys(F0_NAMES, np.nan)
    if len(y) < MIN_LEN:
        return out
    snd = parselmouth.Sound(y.astype(np.float64), sampling_frequency=sr)
    pitch = snd.to_pitch(time_step=0.01, pitch_floor=fmin, pitch_ceiling=fmax)
    f0 = pitch.selected_array["frequency"]
    voiced = f0 > 0
    out["voiced_frac"] = float(voiced.mean()) if len(f0) else np.nan
    if voiced.sum() >= 10:
        st = 12 * np.log2(f0[voiced] / 100.0)   # 100 Hz 기준 반음
        out["f0_mean_st"] = float(st.mean())
        out["f0_std_st"] = float(st.std())
        out["f0_range_st"] = float(np.percentile(st, 95) - np.percentile(st, 5))
        try:
            pp = call(snd, "To PointProcess (periodic, cc)", fmin, fmax)
            out["jitter_local"] = float(call(pp, "Get jitter (local)", 0, 0, 1e-4, 0.02, 1.3))
            out["shimmer_local"] = float(call([snd, pp], "Get shimmer (local)",
                                              0, 0, 1e-4, 0.02, 1.3, 1.6))
        except Exception:
            pass
    try:
        harm = snd.to_harmonicity_cc(time_step=0.01, minimum_pitch=fmin)
        out["hnr_db"] = float(call(harm, "Get mean", 0, 0))
    except Exception:
        pass
    return out


def pause_feats(intervals, total_s):
    out = dict.fromkeys(PAUSE_NAMES, np.nan)
    if total_s <= 0 or not intervals:
        return out
    gaps = [g for g in complement(intervals, total_s)
            if g[0] > 0 and g[1] < total_s]            # 앞뒤 무음은 쉼으로 세지 않는다
    speech_s = sum(e - s for s, e in intervals)
    span = intervals[-1][1] - intervals[0][0]
    pause_s = sum(e - s for s, e in gaps)
    out["pause_ratio"] = pause_s / span if span > 0 else np.nan
    out["pauses_per_min"] = len(gaps) / (span / 60) if span > 0 else np.nan
    out["pause_mean_s"] = pause_s / len(gaps) if gaps else 0.0
    out["speech_run_mean_s"] = speech_s / len(intervals)
    out["speech_runs_per_s"] = len(intervals) / span if span > 0 else np.nan
    return out


def extract(y, sr=SR, with_pause_from=None):
    """신호 하나의 특징. with_pause_from=(intervals, total_s)면 pause 묶음도 넣는다."""
    feats = {**mel_feats(y, sr), **f0_feats(y, sr)}
    if with_pause_from is not None:
        feats.update(pause_feats(*with_pause_from))
    return feats


def windows(y, intervals, sr=SR, win_s=4.0):
    """말소리 구간을 이어 붙인 뒤 겹치지 않는 win_s 초 창으로 자른다(누수 실험용)."""
    sp = concat(y, intervals, sr)
    n = int(win_s * sr)
    return [sp[i:i + n] for i in range(0, len(sp) - n + 1, n)]
