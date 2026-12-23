from queue import Queue
from unittest.mock import Mock, patch

import pytest
from PySide6.QtCore import QSize
from PySide6.QtWidgets import QApplication

from core.asr_process import ASRProcess, ASRRequest, ASRResponse
from core.model_catalog import get_installed_models, get_model_info
from gui.main_window import MainWindow
from gui.settings_panel import SettingsPanel
from utils.config import AppConfig


def test_partial_qwen_models_are_not_selectable(tmp_path):
    info = get_model_info("qwen3-asr-1.7b-int8")
    directory = tmp_path / info.model_dir
    for name in info.required_files[:-1]:
        file = directory / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.touch()
    assert info not in get_installed_models(tmp_path)
    (directory / info.required_files[-1]).touch()
    assert info in get_installed_models(tmp_path)


def test_idle_timer_unloads_and_reloads_for_next_request():
    asr = ASRProcess("fake", idle_timeout=120)
    active = False
    responses = Queue()

    def start_worker():
        nonlocal active
        active = True
        asr._idle = False

    def stop_worker():
        nonlocal active
        active = False

    class Timer:
        def __init__(self, delay, callback):
            self.callback = callback

        def start(self):
            pass

        def cancel(self):
            pass

    with (
        patch.object(ASRProcess, "is_running", property(lambda self: active)),
        patch.object(asr, "_start_worker", side_effect=start_worker),
        patch.object(asr, "_stop_worker", side_effect=stop_worker),
        patch.object(asr, "_queue_out", responses),
        patch.object(asr, "send", side_effect=lambda req: responses.put(ASRResponse(req.task_id, text="粵語"))),
        patch("core.asr_process.threading.Timer", Timer),
    ):
        asr.start()
        previous_timer = asr._idle_timer
        assert asr.send_and_wait(ASRRequest("first", b"audio")).text == "粵語"
        previous_timer.callback()
        assert asr.is_running
        asr._idle_timer.callback()
        assert asr.is_idle and not asr.is_running
        assert asr.send_and_wait(ASRRequest("second", b"audio")).text == "粵語"
        assert asr.is_running and not asr.is_idle
        asr.stop()
        assert not asr.is_running and not asr.is_idle


def test_voice_app_starts_model_without_an_idle_timer(tmp_path, monkeypatch):
    from app.app import VoiceApp

    app = object.__new__(VoiceApp)
    app._config = AppConfig()
    app._lifecycle = Mock()
    info = get_model_info(app._config.asr.model)
    for name in info.required_files:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    app._resolve_model_dir = lambda: tmp_path
    with patch.object(ASRProcess, "_start_worker") as start, patch("core.asr_process.threading.Timer") as timer:
        app._init_asr()
        start.assert_called_once()
        timer.assert_not_called()
        assert app._asr_process._idle_timeout == 0
        app._lifecycle.register_shutdown.assert_called_once_with(app._asr_process.stop)


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def test_llm_settings_scroll_without_squeezing_controls(qapp, tmp_path, monkeypatch):
    from core.recording_db import RecordingDatabase

    monkeypatch.setattr(RecordingDatabase, "DB_PATH", tmp_path / "history.db")
    panel = SettingsPanel(AppConfig())
    panel._tabs.setCurrentWidget(panel._tab_llm)
    panel.resize(800, 535)
    panel.show()
    qapp.processEvents()
    scroll = panel._tab_llm
    assert scroll.verticalScrollBar().maximum() > 0
    assert panel._temperature_spin.height() >= panel._temperature_spin.minimumSizeHint().height()
    scroll.verticalScrollBar().setValue(scroll.verticalScrollBar().maximum())
    assert scroll.verticalScrollBar().value() > 0
    panel.close()


def test_main_window_size_survives_close(qapp, tmp_path, monkeypatch):
    from gui import main_window

    monkeypatch.setattr(main_window, "APP_DATA_DIR", tmp_path)
    first = MainWindow()
    first.resize(793, 620)
    first.show()
    qapp.processEvents()
    first.force_close()
    second = MainWindow()
    assert second.size() == QSize(793, 620)
    second.force_close()
