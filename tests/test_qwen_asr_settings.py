from concurrent.futures import Future
from dataclasses import replace
from threading import Lock
from unittest.mock import ANY, Mock

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from core.asr_engine import ASREngine
from core.model_catalog import get_model_info
from utils.config import AppConfig, QwenASRConfig, _config_to_dict, _dict_to_config
from utils.input_context import extract_hotwords


def test_qwen_config_preserves_defaults_and_serializes_options():
    old = _dict_to_config({"asr": {"model": "qwen3-asr-1.7b-int8"}})
    assert old.asr.qwen == QwenASRConfig()
    assert not old.asr.qwen.use_input_context
    edited = replace(old, asr=replace(old.asr, qwen=QwenASRConfig(
        cpu_threads=6, segment_seconds=21, max_new_tokens=408, max_total_len=1536,
        temperature=0.14, top_p=0.92, use_input_context=True,
    )))
    assert _dict_to_config(_config_to_dict(edited)).asr == edited.asr
    assert _dict_to_config({"asr": {"qwen": "unknown"}}).asr.qwen == QwenASRConfig()


def test_app_sends_context_to_asr_request_only():
    from app.app import VoiceApp
    from core.asr_process import ASRResponse

    app = object.__new__(VoiceApp)
    app._ensure_asr = lambda: True
    app._asr_process = Mock()
    app._asr_process.send_and_wait.return_value = ASRResponse("id", text="本機逐字稿")
    result = app._try_recognize(b"\0" * 6400, hotwords="OpenRouter,NVIDIA")
    request = app._asr_process.send_and_wait.call_args.args[0]
    assert result.text == "本機逐字稿"
    assert request.hotwords == "OpenRouter,NVIDIA"


def test_model_options_and_hotwords_reach_sherpa(tmp_path, monkeypatch):
    import sherpa_onnx

    info = get_model_info("qwen3-asr-1.7b-int8")
    for name in info.required_files:
        file = tmp_path / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.touch()

    qwen = QwenASRConfig(cpu_threads=6, max_total_len=1536, max_new_tokens=330, temperature=.019, top_p=.89)
    recognizer = Mock()
    stream = recognizer.create_stream.return_value
    stream.result.text = "完成"
    stream.result.tokens = []
    stream.result.timestamps = []
    factory = Mock(return_value=recognizer)
    monkeypatch.setattr(sherpa_onnx.OfflineRecognizer, "from_qwen3_asr", factory)
    engine = ASREngine(tmp_path, info, qwen)
    engine.load_model()
    assert all(factory.call_args.kwargs[key] == value for key, value in qwen.engine_options().items())
    samples = np.zeros(1600, dtype=np.float32).tobytes()
    assert engine.recognize(samples, hotwords="OpenRouter,資源用量").text == "完成"
    stream.set_option.assert_called_once_with("hotwords", "OpenRouter,資源用量")


def test_context_hints_are_bounded():
    hints = extract_hotwords("OpenRouter openrouter Nvidia 粵語識別", "api <|im_start|> Alpha Beta Gamma Delta")
    words = hints.split(",")
    assert len(words) <= 6
    assert words.count("openrouter") == 1
    assert "粵語識別" in words
    assert "<" not in hints and "|" not in hints


@pytest.mark.parametrize("enabled,hotwords", [(True, "NVIDIA"), (True, ""), (True, None), (False, "NVIDIA")])
def test_recording_uses_only_ready_enabled_context_without_gating_paste(monkeypatch, enabled, hotwords):
    from app.app import AsrOutcome, RecordingInput, VoiceApp
    from utils.clipboard import ClipboardManager

    app = object.__new__(VoiceApp)
    config = AppConfig()
    app._config = replace(
        config, llm=replace(config.llm, enabled=False),
        asr=replace(config.asr, model="qwen3-asr-1.7b-int8", qwen=QwenASRConfig(use_input_context=enabled)),
    )
    app._processing_lock = Lock()
    app._flow_gen = 1
    app._target_hwnd = 4
    app._recording_db = app._hotword = app._text_processor = None
    app._invoke_flow_text = Mock()
    app._try_recognize = Mock(return_value=AsrOutcome(text="本機逐字稿"))
    result = Future()
    if hotwords is not None:
        result.set_result(hotwords)
    if not enabled or hotwords is None:
        monkeypatch.setattr(result, "result", Mock(side_effect=AssertionError("前文不可阻塞識別")))
    app._recording_input = RecordingInput(1, 4, result)
    paste = Mock(return_value=True)
    monkeypatch.setattr(ClipboardManager, "paste_text", paste)

    audio_bytes = b"\0" * 64000
    app._process_audio(audio_bytes, gen=1)

    options = {"hotwords": hotwords} if enabled and hotwords else {}
    app._try_recognize.assert_called_once_with(audio_bytes, abort_gen=1, **options)
    paste.assert_called_once_with("本機逐字稿", restore=False, expect_hwnd=4, restore_delay=1.0, timings=ANY)


@pytest.mark.parametrize("enabled", [True, False])
def test_background_context_only_starts_one_worker_when_enabled(monkeypatch, enabled):
    from app import app as app_module

    app = object.__new__(app_module.VoiceApp)
    config = AppConfig()
    app._config = replace(config, asr=replace(
        config.asr, model="qwen3-asr-1.7b-int8", qwen=QwenASRConfig(use_input_context=enabled),
    ))
    app._flow_gen = 1
    app._target_hwnd = 4
    app._processing_lock = Lock()
    app._input_capture_lock = Lock()
    app._spawn_worker = Mock()
    capture = Mock(return_value="NVIDIA")
    monkeypatch.setattr(app_module, "capture_hotwords", capture)

    app._start_recording_input_capture(1)
    app._flow_gen = 2
    app._start_recording_input_capture(2)
    assert app._recording_input is None
    if not enabled:
        app._spawn_worker.assert_not_called()
        capture.assert_not_called()
        return

    app._spawn_worker.assert_called_once()
    app._spawn_worker.call_args.args[0]()
    capture.assert_called_once_with(4)
    app._start_recording_input_capture(2)
    assert app._recording_input.generation == 2


def test_panel_saves_restores_and_resets_qwen_settings(tmp_path, monkeypatch):
    from core.recording_db import RecordingDatabase
    from gui.settings_panel import SettingsPanel
    from utils import paths

    folder = tmp_path / "models"
    info = get_model_info("qwen3-asr-1.7b-int8")
    for name in info.required_files:
        file = folder / info.model_dir / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.touch()
    monkeypatch.setattr(paths, "MODELS_DIR", folder)
    monkeypatch.setattr(RecordingDatabase, "DB_PATH", tmp_path / "history.db")
    app = QApplication.instance() or QApplication([])
    config = AppConfig()
    config = replace(config, asr=replace(config.asr, model=info.key))
    panel = SettingsPanel(config)
    panel.show_asr_tab()
    panel.show()
    app.processEvents()
    assert panel._qwen_group.isVisible()
    assert panel._tabs.tabText(panel._tabs.currentIndex()) == "語音識別"
    assert panel._qwen_input_context.isVisible()
    assert not panel._qwen_input_context.isChecked()

    panel._qwen_threads.setValue(6)
    panel._qwen_segment.setValue(18)
    panel._qwen_total_tokens.setValue(1400)
    panel._qwen_new_tokens.setValue(360)
    panel._qwen_input_context.click()
    saved = panel.get_config()
    assert saved.asr.qwen == QwenASRConfig(
        cpu_threads=6, segment_seconds=18, max_total_len=1400,
        max_new_tokens=360, use_input_context=True,
    )
    panel._reset_qwen_settings()
    assert panel.get_config().asr.qwen == QwenASRConfig()
    panel.load_config(saved)
    assert panel.get_config().asr.qwen == saved.asr.qwen
    panel._qwen_input_context.click()
    assert not panel.get_config().asr.qwen.use_input_context
    panel.close()


def test_qwen_hotkey_budget_retries_when_output_nears_limit():
    from core.asr_engine import ASREngine

    info = get_model_info("qwen3-asr-1.7b-int8")
    engine = ASREngine("unused", model_info=info)
    limited = Mock()
    limited.result.text = "可能截斷"
    limited.result.tokens = ["字"] * 84
    full = Mock()
    full.result.text = "完整逐字稿"
    full.result.tokens = ["完整", "逐字稿"]
    full.result.timestamps = []
    engine._recognizer = Mock()
    engine._recognizer.create_stream.side_effect = [limited, full]

    result = engine.recognize(b"\0" * 64000, hotwords="OpenRouter", adaptive_budget=True)

    assert result.text == full.result.text
    limited.set_option.assert_any_call("max_new_tokens", "96")
    full.set_option.assert_called_once_with("hotwords", "OpenRouter")
