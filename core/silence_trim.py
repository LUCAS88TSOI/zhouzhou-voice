"""保守裁切快捷鍵錄音入面持續低音量嘅區段。"""

import numpy as np

_FRAME_SAMPLES = 160  # 16 kHz 下每格 10 ms
_MIN_GAP_FRAMES = 100
_PADDING_FRAMES = 20


def trim_recording_silence(audio: bytes) -> bytes:
    """回傳供 ASR 使用嘅 float32 音訊，保留每段有聲位置兩側嘅緩衝。"""
    if len(audio) < _FRAME_SAMPLES * _MIN_GAP_FRAMES * 4 or len(audio) % 4:
        return audio

    samples = np.frombuffer(audio, dtype=np.float32)
    frame_count, tail_count = divmod(samples.size, _FRAME_SAMPLES)
    frames = samples[:frame_count * _FRAME_SAMPLES].reshape(frame_count, _FRAME_SAMPLES)
    peaks = np.maximum(-frames.min(axis=1), frames.max(axis=1))
    if tail_count:
        peaks = np.append(peaks, np.max(np.abs(samples[-tail_count:])))
    if not np.isfinite(peaks).all():
        return audio

    # 有連續底噪時參考底噪水平，但將門檻限制喺約 -50 dBFS，
    # 避免喺嘈雜環境提高太多門檻而誤裁細聲語音。
    quiet_peak = float(np.clip(np.percentile(peaks, 20) * 1.8, 0.002, 0.0032))
    # 至少有 120 ms 明顯高過門檻嘅聲音，先將其餘極低音量視作可裁切。
    if np.count_nonzero(peaks > quiet_peak * 2) < 12:
        return audio

    quiet = peaks <= quiet_peak
    boundaries = np.flatnonzero(np.diff(quiet, prepend=False, append=False))
    frame_bytes = _FRAME_SAMPLES * 4
    audio_view = memoryview(audio)
    kept = []
    previous = 0
    for gap_start, gap_end in boundaries.reshape(-1, 2):
        start = gap_start * frame_bytes
        end = min(gap_end * frame_bytes, len(audio))
        if end - start < _MIN_GAP_FRAMES * frame_bytes:
            continue
        if start > 0:
            start += _PADDING_FRAMES * frame_bytes
        if end < len(audio):
            end -= _PADDING_FRAMES * frame_bytes
        kept.append(audio_view[previous:start])
        previous = end

    if not kept:
        return audio
    kept.append(audio_view[previous:])
    return b"".join(kept)
