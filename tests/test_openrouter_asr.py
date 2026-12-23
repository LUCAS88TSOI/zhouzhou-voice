import base64
import io
import json
import wave
from dataclasses import replace
from threading import Lock
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import urllib3

from app.app import VoiceApp
from core import openrouter_asr
from core.asr_process import ASRRequest, ASRResponse
from core.openrouter_asr import OpenRouterASR, OpenRouterASRError
from utils.config import AppConfig, OpenRouterASRConfig, _config_to_dict, _dict_to_config


def _cloud_config():
    config = AppConfig()
    return replace(config, asr=replace(
        config.asr, provider="openrouter", openrouter=OpenRouterASRConfig(api_key="test-key"),
    ))


def _response(text):
    return SimpleNamespace(status=200, data=json.dumps({"text": text}).encode())


def test_openrouter_encodes_pcm_and_sends_only_supported_fields(monkeypatch):
    config = OpenRouterASRConfig(model="openai/whisper-large-v3-turbo")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    http = Mock(return_value=_response(" 廣東話測試 "))
    monkeypatch.setattr(openrouter_asr._POOL, "request", http)
    samples = np.array([-2, 0, 0.5, 2], dtype="<f4")

    result = OpenRouterASR(config).send_and_wait(ASRRequest("job", samples.tobytes(), hotwords="私有前文"))

    assert result.task_id == "job"
    assert result.text == "廣東話測試"
    args, kwargs = http.call_args
    assert args == ("POST", "https://openrouter.ai/api/v1/audio/transcriptions")
    assert kwargs["headers"]["Authorization"] == "Bearer test-key"
    assert not kwargs["redirect"] and not kwargs["retries"]
    body = json.loads(kwargs["body"])
    assert set(body) == {"model", "input_audio"}
    assert body["model"] == config.model
    assert body["input_audio"]["format"] == "wav"
    with wave.open(io.BytesIO(base64.b64decode(body["input_audio"]["data"]))) as wav:
        assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate(), wav.getnframes()) == (1, 2, 16000, 4)
        assert np.frombuffer(wav.readframes(4), dtype="<i2").tolist() == [-32767, 0, 16383, 32767]


@pytest.mark.parametrize("status,hint", [(401, "API Key 無效"), (402, "餘額不足"), (429, "用量上限"), (502, "暫時")])
def test_openrouter_http_error_does_not_expose_raw_response(monkeypatch, status, hint):
    http = Mock(return_value=SimpleNamespace(status=status, data=b"test-key"))
    monkeypatch.setattr(openrouter_asr._POOL, "request", http)
    with pytest.raises(OpenRouterASRError, match=hint) as error:
        OpenRouterASR(_cloud_config().asr.openrouter).send_and_wait(ASRRequest("job", bytes(4)))
    assert "test-key" not in str(error.value)
    http.assert_called_once()


def test_openrouter_cancellation_missing_key_and_timeout(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    http = Mock(side_effect=urllib3.exceptions.ReadTimeoutError(None, None, "test-key"))
    monkeypatch.setattr(openrouter_asr._POOL, "request", http)
    request = ASRRequest("job", bytes(4))
    cloud = OpenRouterASR(_cloud_config().asr.openrouter)
    with pytest.raises(InterruptedError):
        cloud.send_and_wait(request, should_cancel=lambda: True)
    with pytest.raises(OpenRouterASRError, match="填寫 OpenRouter API Key"):
        OpenRouterASR(OpenRouterASRConfig()).send_and_wait(request)
    http.assert_not_called()
    with pytest.raises(TimeoutError, match="逾時"):
        cloud.send_and_wait(request)


def test_openrouter_discards_response_after_cancellation(monkeypatch):
    cancelled = False

    def request(*args, **kwargs):
        nonlocal cancelled
        cancelled = True
        return _response("已取消嘅轉錄")

    monkeypatch.setattr(openrouter_asr._POOL, "request", request)
    cloud = OpenRouterASR(_cloud_config().asr.openrouter)
    with pytest.raises(InterruptedError):
        cloud.send_and_wait(ASRRequest("job", bytes(4)), should_cancel=lambda: cancelled)


def test_openrouter_settings_and_legacy_config(monkeypatch):
    from PySide6.QtWidgets import QApplication, QLineEdit

    from gui.settings_panel import SettingsPanel

    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    qt = QApplication.instance() or QApplication([])
    old = _dict_to_config({"asr": {"model": "qwen3-asr-1.7b-int8", "openrouter": False}})
    assert old.asr.provider == "local"
    assert old.asr.desktop_model == old.asr.model
    panel = SettingsPanel(old)
    panel.show_asr_tab()
    panel.show()
    qt.processEvents()
    try:
        assert panel._asr_provider.currentText() == "本機（離線）"
        assert panel._openrouter_asr_settings.isHidden()
        panel._asr_provider.setCurrentText("OpenRouter（雲端）")
        assert panel._openrouter_asr_settings.isVisible()
        assert panel._tab_asr_inner.isHidden()
        assert panel._openrouter_asr_key.echoMode() == QLineEdit.EchoMode.Password
        assert panel._openrouter_asr_model.currentText() == "qwen/qwen3-asr-1.7b"
        panel._openrouter_asr_model.setEditText("openai/whisper-1")
        panel._openrouter_asr_key.setText("test-key")
        saved = _dict_to_config(_config_to_dict(panel.get_config()))
        assert saved.asr.provider == "openrouter"
        assert saved.asr.desktop_model == "openai/whisper-1"
        assert saved.asr.openrouter.api_key == "test-key"
        panel.load_config(old)
        assert panel._asr_provider.currentText() == "本機（離線）"
        assert panel._openrouter_asr_key.text() == ""
    finally:
        panel.close()


def test_cloud_hotkey_uses_cloud_but_loopback_api_routes_to_local(monkeypatch):
    from utils.clipboard import ClipboardManager

    app = object.__new__(VoiceApp)
    config = _cloud_config()
    app._config = replace(
        config, llm=replace(config.llm, enabled=False),
        history=replace(config.history, enabled=True, min_duration=0),
    )
    app._processing_lock = Lock()
    app._flow_gen = 1
    app._target_hwnd = 42
    app._recording_db = Mock()
    app._hotword = app._text_processor = None
    app._invoke_gui = app._invoke_flow_text = Mock()
    app._asr_process = Mock(is_running=True)
    app._asr_process.send_and_wait.return_value = ASRResponse("local", text="本機逐字稿")
    http = Mock(return_value=_response("雲端逐字稿"))
    paste = Mock(return_value=True)
    monkeypatch.setattr(openrouter_asr._POOL, "request", http)
    monkeypatch.setattr(ClipboardManager, "paste_text", paste)

    audio = np.full(16000, 0.1, dtype="<f4").tobytes()
    app._process_audio(audio, gen=1)
    paste.assert_called_once()
    assert paste.call_args.args == ("雲端逐字稿",)
    assert paste.call_args.kwargs["expect_hwnd"] == 42
    saved = app._recording_db.insert.call_args.kwargs
    assert saved["audio_bytes"] is audio
    assert saved["model_key"] == config.asr.openrouter.model
    app._asr_process.send_and_wait.assert_not_called()
    assert app._server_transcribe(audio) == "本機逐字稿"
    http.assert_called_once()


def test_cloud_only_mode_skips_loading_a_local_model():
    app = object.__new__(VoiceApp)
    app._config = _cloud_config()
    app._resolve_model_dir = Mock()

    app._init_asr()

    app._resolve_model_dir.assert_not_called()
    assert app._needs_local_asr(replace(app._config, server=replace(app._config.server, enabled=True)))


def test_cloud_file_outputs_use_chunk_times_and_preserve_all_text(monkeypatch, tmp_path):
    from transcribe.file_transcriber import FileTranscriber

    source = tmp_path / "recording.wav"
    source.touch()
    pcm = tmp_path / "decoded.pcm"
    pcm.write_bytes(bytes(3 * 64000))
    http = Mock(side_effect=[_response("第一段 @名"), _response("第二段")])
    monkeypatch.setattr(openrouter_asr._POOL, "request", http)
    transcriber = FileTranscriber(OpenRouterASR(_cloud_config().asr.openrouter), 2, 0, chunk_timestamps=True)
    monkeypatch.setattr(transcriber, "_extract_full_audio", lambda *args: pcm)

    result = transcriber.transcribe(source)

    assert result.text == "第一段 @名\n第二段"
    assert "@名" in source.with_suffix(".txt").read_text(encoding="utf-8")
    assert json.loads(source.with_suffix(".json").read_text(encoding="utf-8")) == {
        "tokens": ["第一段 @名", "第二段"], "timestamps": [0.0, 2.0],
    }
    subtitles = source.with_suffix(".srt").read_text(encoding="utf-8")
    assert "00:00:00,000 --> 00:00:02,000" in subtitles
    assert "00:00:02,000 --> 00:00:03,000" in subtitles


def test_cloud_file_does_not_save_incomplete_outputs(monkeypatch, tmp_path):
    from transcribe.file_transcriber import FileTranscriber

    source = tmp_path / "recording.wav"
    source.touch()
    pcm = tmp_path / "decoded.pcm"
    pcm.write_bytes(bytes(3 * 64000))
    http = Mock(side_effect=[_response("第一段"), SimpleNamespace(status=402)])
    monkeypatch.setattr(openrouter_asr._POOL, "request", http)
    transcriber = FileTranscriber(OpenRouterASR(_cloud_config().asr.openrouter), 2, 0, chunk_timestamps=True)
    monkeypatch.setattr(transcriber, "_extract_full_audio", lambda *args: pcm)

    with pytest.raises(OpenRouterASRError, match="餘額不足"):
        transcriber.transcribe(source)
    assert list(tmp_path.iterdir()) == [source]
