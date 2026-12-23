from dataclasses import replace
from threading import Lock
from unittest.mock import ANY, Mock

import numpy as np
import pytest

from core.silence_trim import trim_recording_silence


def _audio(*parts: tuple[int, float]) -> bytes:
    return b"".join(np.full(ms * 16, level, dtype=np.float32).tobytes() for ms, level in parts)


def test_trims_long_gaps_but_preserves_short_gaps_and_quiet_speech():
    original = _audio(
        (1200, 0.001), (300, 0.05), (700, 0.001), (150, 0.005),
        (1800, 0.001), (250, 0.06), (1001, 0.001),
    )
    expected = _audio(
        (200, 0.001), (300, 0.05), (700, 0.001), (150, 0.005),
        (400, 0.001), (250, 0.06), (200, 0.001),
    )
    assert trim_recording_silence(original) == expected


@pytest.mark.parametrize("original", [
    _audio((1600, 0.0)),
    _audio((1300, 0.001), (30, 0.06), (1300, 0.001)),
    _audio((300, 0.06), (1400, 0.004), (300, 0.06)),
    _audio((300, 0.06), (990, 0.0), (300, 0.06)),
    _audio((1000, float("nan")), (300, 0.06)),
    b"x",
], ids=["silence", "single-click", "loud-noise", "short-pause", "non-finite", "invalid-pcm"])
def test_preserves_audio_with_no_reliable_speech_or_no_safe_gap(original):
    assert trim_recording_silence(original) is original


def test_qwen_hotkey_pipeline_recognizes_trimmed_audio_and_keeps_original_history(monkeypatch):
    from app.app import AsrOutcome, VoiceApp
    from utils.clipboard import ClipboardManager
    from utils.config import AppConfig

    app = object.__new__(VoiceApp)
    config = AppConfig()
    app._config = replace(
        config,
        asr=replace(config.asr, model="qwen3-asr-1.7b-int8"),
        audio=replace(config.audio, long_audio_threshold=2),
        history=replace(config.history, enabled=True, min_duration=0),
        llm=replace(config.llm, enabled=False),
    )
    app._processing_lock = Lock()
    app._flow_gen = 1
    app._target_hwnd = 4
    app._recording_db = Mock()
    app._hotword = app._text_processor = None
    app._invoke_gui = Mock()
    app._invoke_flow_text = Mock()
    app._recognize_long_audio = Mock()
    app._try_recognize = Mock(return_value=AsrOutcome(text="識別測試"))
    paste = Mock(return_value=True)
    monkeypatch.setattr(ClipboardManager, "paste_text", paste)

    original = _audio((2000, 0.0), (400, 0.02), (2000, 0.0))
    app._process_audio(original, gen=1)

    app._recognize_long_audio.assert_not_called()
    app._try_recognize.assert_called_once_with(_audio((200, 0.0), (400, 0.02), (200, 0.0)), abort_gen=1)
    assert app._recording_db.insert.call_args.kwargs["audio_bytes"] is original
    assert app._recording_db.insert.call_args.kwargs["duration"] == 4.4
    paste.assert_called_once_with("識別測試", restore=False, expect_hwnd=4, restore_delay=1.0, timings=ANY)
    assert "寫入歷史" in paste.call_args.kwargs["timings"]
    assert "總計" in paste.call_args.kwargs["timings"]


def test_partial_long_recording_is_saved_and_shown_without_auto_paste(monkeypatch):
    from app.app import AsrFailure, AsrOutcome, VoiceApp
    from utils.clipboard import ClipboardManager
    from utils.config import AppConfig

    app = object.__new__(VoiceApp)
    config = AppConfig()
    app._config = replace(config, history=replace(config.history, enabled=True, min_duration=0))
    app._processing_lock = Lock()
    app._flow_gen = 1
    app._recording_db = Mock()
    app._invoke_gui = Mock()
    app._invoke_flow_text = Mock()
    app._try_recognize = Mock(side_effect=[AsrOutcome(text="第一段"), AsrOutcome(failure=AsrFailure.TIMEOUT)])
    paste = Mock()
    monkeypatch.setattr(ClipboardManager, "paste_text", paste)
    audio = _audio((75000, 0.03))

    app._process_audio(audio, gen=1)

    paste.assert_not_called()
    saved = app._recording_db.insert.call_args.kwargs
    assert saved["audio_bytes"] is audio
    assert "第 2 段未能識別" in saved["asr_text"]
    assert any("部分轉錄結果" in call.args[1] for call in app._invoke_flow_text.call_args_list)


def test_merge_overlapping_words_keeps_punctuation_and_short_repeated_words():
    from app.app import _merge_text_overlap_parts

    assert _merge_text_overlap_parts(["聽日有會議。", "有會議，之後食飯"]) == "聽日有會議。之後食飯"
    assert _merge_text_overlap_parts(["我用 React Hooks", "react hooks OK"]) == "我用 React Hooks OK"
    assert _merge_text_overlap_parts(["係", "係呀"]) == "係係呀"
    assert _merge_text_overlap_parts(["very good", "very good"], max_check=0) == "very good very good"


def test_long_recording_prefers_pause_before_segment_limit():
    from app.app import AsrOutcome, VoiceApp
    from utils.config import AppConfig

    app = object.__new__(VoiceApp)
    config = AppConfig()
    app._config = replace(config, audio=replace(config.audio, segment_seconds=6, segment_overlap=1))
    app._invoke_gui = Mock()
    app._try_recognize = Mock(return_value=AsrOutcome(text="開會時間"))
    audio = _audio((5400, 0.1), (300, 0.0), (5300, 0.1))

    assert app._recognize_long_audio(audio).ok
    first, second, *_ = app._try_recognize.call_args_list
    first_length = len(first.args[0])
    assert 5.4 * 64000 < first_length < 5.7 * 64000
    assert second.args[0] == audio[first_length - 64000:first_length + 5 * 64000]
