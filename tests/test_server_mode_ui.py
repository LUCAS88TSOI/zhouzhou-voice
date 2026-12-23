"""伺服器模式開關：設定頁 load_config → UI → get_config 往返。"""

import dataclasses
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from utils.config import AppConfig, ServerConfig


@pytest.fixture(scope="module")
def qapp():
    try:
        from PySide6.QtWidgets import QApplication
    except ImportError:
        pytest.skip("未安裝 PySide6")
    return QApplication.instance() or QApplication(sys.argv)


@pytest.fixture
def panel(qapp, tmp_path, monkeypatch):
    from core.recording_db import RecordingDatabase
    from gui.settings_panel import SettingsPanel

    monkeypatch.setattr(RecordingDatabase, "DB_PATH", tmp_path / "recordings.db")
    p = SettingsPanel(AppConfig())
    yield p
    p.deleteLater()


def test_default_off(panel):
    assert panel.get_config().server.enabled is False


def test_round_trip(panel):
    cfg = dataclasses.replace(AppConfig(), server=ServerConfig(enabled=True, port=23456))
    panel.load_config(cfg)
    assert panel._server_enabled_check.isChecked()
    assert "23456" in panel._server_url_label.text()
    assert panel.get_config().server == ServerConfig(enabled=True, port=23456)


def test_toggle_reflected(panel):
    panel._server_enabled_check.setChecked(True)
    panel._server_port_spin.setValue(30000)
    assert panel.get_config().server == ServerConfig(enabled=True, port=30000)


def test_lite_checkbox_round_trip(panel):
    cfg = dataclasses.replace(AppConfig(), server=ServerConfig(enabled=True, lite=True))
    panel.load_config(cfg)
    assert panel._server_lite_check.isChecked()
    assert panel.get_config().server.lite is True


def test_lite_checkbox_disabled_when_server_off(panel):
    panel._server_enabled_check.setChecked(False)
    assert not panel._server_lite_check.isEnabled()
    panel._server_enabled_check.setChecked(True)
    assert panel._server_lite_check.isEnabled()
