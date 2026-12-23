"""
伺服器模式：開關、精簡初始化、識別管線、切換重啟。
"""
from __future__ import annotations

import os
import sys
from dataclasses import replace
from unittest.mock import MagicMock

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from utils.config import AppConfig, ServerConfig, _config_to_dict, _dict_to_config  # noqa: E402


def _make_app():
    from app.app import VoiceApp
    va = object.__new__(VoiceApp)
    VoiceApp.__init__(va)
    va._invoke_gui = MagicMock()
    return va


class TestServerConfig:
    def test_default_disabled(self):
        cfg = AppConfig()
        assert cfg.server.enabled is False
        assert 1024 <= cfg.server.port <= 65535

    def test_round_trip(self):
        cfg = replace(AppConfig(), server=ServerConfig(enabled=True, port=23456, lite=True))
        back = _dict_to_config(_config_to_dict(cfg))
        assert back.server == ServerConfig(enabled=True, port=23456, lite=True)

    def test_lite_default_false(self):
        assert ServerConfig().lite is False

    def test_bad_port_falls_back(self):
        assert ServerConfig(port="abc").port == ServerConfig().port
        assert ServerConfig(port=80).port == ServerConfig().port
        assert ServerConfig(port=70000).port == ServerConfig().port


class TestLiteInitialize:
    def test_server_mode_skips_recorder_hotkey_llm(self, monkeypatch):
        va = _make_app()
        cfg = replace(AppConfig(), server=ServerConfig(enabled=True, lite=True))
        monkeypatch.setattr("app.app.ConfigManager.load", staticmethod(lambda: cfg))
        monkeypatch.setattr("app.app.ConfigManager.cleanup_temp_files", staticmethod(lambda: None))
        monkeypatch.setattr("app.app.setup_logging", lambda: None)
        va._lifecycle = MagicMock()

        called: list[str] = []
        for name in ("_init_recorder", "_init_hotkey", "_init_repolish_hotkey",
                     "_init_polish_selection_hotkey", "_init_target_window_tracker",
                     "_init_llm", "_init_asr", "_init_text_processor", "_init_hotword",
                     "_init_recording_db", "_init_gui", "_init_server"):
            monkeypatch.setattr(va, name, lambda n=name: called.append(n))

        va._initialize()

        for skipped in ("_init_recorder", "_init_hotkey", "_init_repolish_hotkey",
                        "_init_polish_selection_hotkey", "_init_target_window_tracker",
                        "_init_llm"):
            assert skipped not in called, skipped
        for needed in ("_init_asr", "_init_text_processor", "_init_hotword",
                       "_init_gui", "_init_server"):
            assert needed in called, needed

    def test_normal_mode_does_not_start_server(self, monkeypatch):
        va = _make_app()
        monkeypatch.setattr("app.app.ConfigManager.load", staticmethod(lambda: AppConfig()))
        monkeypatch.setattr("app.app.ConfigManager.cleanup_temp_files", staticmethod(lambda: None))
        monkeypatch.setattr("app.app.setup_logging", lambda: None)
        va._lifecycle = MagicMock()
        called: list[str] = []
        for name in ("_init_recorder", "_init_hotkey", "_init_repolish_hotkey",
                     "_init_polish_selection_hotkey", "_init_target_window_tracker",
                     "_init_llm", "_init_asr", "_init_text_processor", "_init_hotword",
                     "_init_recording_db", "_init_gui", "_init_server"):
            monkeypatch.setattr(va, name, lambda n=name: called.append(n))

        va._initialize()

        assert "_init_server" not in called
        assert "_init_recorder" in called


class TestFullModeWithServer:
    def test_full_app_plus_server(self, monkeypatch):
        """enabled 但非精簡：完整功能照開，另外加開接口。"""
        va = _make_app()
        cfg = replace(AppConfig(), server=ServerConfig(enabled=True, lite=False))
        monkeypatch.setattr("app.app.ConfigManager.load", staticmethod(lambda: cfg))
        monkeypatch.setattr("app.app.ConfigManager.cleanup_temp_files", staticmethod(lambda: None))
        monkeypatch.setattr("app.app.setup_logging", lambda: None)
        va._lifecycle = MagicMock()
        called: list[str] = []
        for name in ("_init_recorder", "_init_hotkey", "_init_repolish_hotkey",
                     "_init_polish_selection_hotkey", "_init_target_window_tracker",
                     "_init_llm", "_init_asr", "_init_text_processor", "_init_hotword",
                     "_init_recording_db", "_init_gui", "_init_server"):
            monkeypatch.setattr(va, name, lambda n=name: called.append(n))

        va._initialize()

        for needed in ("_init_recorder", "_init_hotkey", "_init_llm", "_init_gui", "_init_server"):
            assert needed in called, needed
        assert called.index("_init_server") > called.index("_init_asr")

    def test_lite_without_enabled_is_ignored(self):
        assert ServerConfig(enabled=False, lite=True).is_lite is False
        assert ServerConfig(enabled=True, lite=True).is_lite is True
        assert ServerConfig(enabled=True, lite=False).is_lite is False


class TestServerTranscribe:
    def _app(self):
        from app.app import AsrOutcome
        va = _make_app()
        va._config = AppConfig()
        va._try_recognize = MagicMock(return_value=AsrOutcome(text="raw"))
        va._recognize_long_audio = MagicMock(return_value=AsrOutcome(text="long"))
        va._text_processor = MagicMock(process=lambda t: t + "|tp")
        va._hotword = MagicMock(correct=lambda t: t + "|hw")
        return va

    def test_short_audio_runs_text_processor_and_hotword(self):
        va = self._app()
        pcm = np.zeros(16000, np.float32).tobytes()
        assert va._server_transcribe(pcm) == "raw|tp|hw"
        va._recognize_long_audio.assert_not_called()

    def test_long_audio_uses_segmented(self):
        va = self._app()
        secs = int(va._config.audio.long_audio_threshold) + 5
        pcm = np.zeros(16000 * secs, np.float32).tobytes()
        assert va._server_transcribe(pcm) == "long|tp|hw"

    def test_empty_result_returns_empty(self):
        from app.app import AsrOutcome
        va = self._app()
        va._try_recognize = MagicMock(return_value=AsrOutcome(text=""))
        assert va._server_transcribe(np.zeros(160, np.float32).tobytes()) == ""

    def test_failure_raises(self):
        import pytest
        from app.app import AsrFailure, AsrOutcome
        va = self._app()
        va._try_recognize = MagicMock(return_value=AsrOutcome(failure=AsrFailure.NOT_READY))
        with pytest.raises(RuntimeError):
            va._server_transcribe(np.zeros(160, np.float32).tobytes())


class TestToggleRestarts:
    def test_toggle_change_saves_and_restarts(self, monkeypatch):
        va = _make_app()
        va._config = AppConfig()
        saved: list = []
        monkeypatch.setattr("app.app.ConfigManager.save", staticmethod(lambda c: saved.append(c)))
        va._restart_app = MagicMock()

        new = replace(va._config, server=ServerConfig(enabled=True))
        va._apply_config(new)

        assert saved and saved[-1].server.enabled is True
        va._restart_app.assert_called_once()

    def test_unrelated_change_does_not_restart(self, monkeypatch):
        va = _make_app()
        va._config = AppConfig()
        monkeypatch.setattr("app.app.ConfigManager.save", staticmethod(lambda c: None))
        va._restart_app = MagicMock()

        va._apply_config(replace(va._config, ui=replace(va._config.ui, show_indicator=False)))

        va._restart_app.assert_not_called()


class TestRestartMutexWait:
    def test_waits_until_mutex_free(self, monkeypatch):
        import main
        results = iter([False, False, True])
        monkeypatch.setattr(main, "_try_acquire_mutex", lambda: next(results))
        monkeypatch.setattr(main.time, "sleep", lambda s: None)
        assert main._acquire_instance(wait_seconds=30) is True

    def test_gives_up_after_timeout(self, monkeypatch):
        import main
        clock = iter(range(0, 1000, 5))
        monkeypatch.setattr(main, "_try_acquire_mutex", lambda: False)
        monkeypatch.setattr(main.time, "sleep", lambda s: None)
        monkeypatch.setattr(main.time, "monotonic", lambda: next(clock))
        assert main._acquire_instance(wait_seconds=30) is False
