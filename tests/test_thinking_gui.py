"""
GUI 層：思考深度下拉＋額外參數 JSON 欄嘅讀寫、預覽、重置（B+A 方案）。

用戶要設定唔會出錯、亦確定有生效 —— GUI 睇得到、重置得返預設、預覽見到
實際會送出咩。
"""

from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from utils.config import AppConfig


@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication

    try:
        return QApplication.instance() or QApplication(sys.argv)
    except ImportError:
        pytest.skip("未安裝 PySide6")


@pytest.fixture
def panel(qapp, tmp_path, monkeypatch):
    from core.recording_db import RecordingDatabase
    from gui.settings_panel import SettingsPanel

    monkeypatch.setattr(RecordingDatabase, "DB_PATH", tmp_path / "recordings.db")
    p = SettingsPanel(AppConfig())
    yield p
    p.deleteLater()


def test_preview_fields_read_ui(panel):
    """`_preview_llm_fields` 要反映當前 UI 值（含新欄位）。"""
    panel._thinking_combo.setCurrentIndex(panel._thinking_combo.findData("high"))
    panel._extra_params_edit.setText('{"top_k": 40}')

    llm = panel._preview_llm_fields()

    assert llm.thinking_depth == "high"
    assert llm.extra_params_json == '{"top_k": 40}'


def test_load_config_sets_thinking_ui(panel):
    """`load_config` 要把 config 嘅思考深度／額外參數填返落 UI。"""
    from dataclasses import replace

    cfg = replace(
        panel._config,
        llm=replace(
            panel._config.llm, thinking_depth="high",
            extra_params_json='{"top_k": 40}',
        ),
    )
    panel.load_config(cfg)

    assert panel._thinking_combo.currentData() == "high"
    assert panel._extra_params_edit.text() == '{"top_k": 40}'


def test_default_llm_params_include_thinking(panel):
    """重置 snapshot 要包埋思考深度同額外參數 —— 否則重置漏咗呢兩欄。"""
    d = panel._default_llm_params()
    assert "thinking_depth" in d
    assert "extra_params_json" in d
    assert d["thinking_depth"] == ""
    assert d["extra_params_json"] == ""


def test_reset_clears_thinking(panel, monkeypatch):
    """撳「恢復預設值」要連思考深度同額外參數一齊清。"""
    from PySide6.QtWidgets import QMessageBox

    monkeypatch.setattr(
        QMessageBox, "question",
        staticmethod(lambda *a, **k: QMessageBox.StandardButton.Yes),
    )

    panel._thinking_combo.setCurrentIndex(panel._thinking_combo.findData("high"))
    panel._extra_params_edit.setText('{"top_k": 40}')

    panel._on_reset_llm_params()

    assert panel._thinking_combo.currentData() == ""
    assert panel._extra_params_edit.text() == ""


def test_wheel_guard_covers_new_widgets(panel):
    """新增嘅 combo/edit 都應該受到滾輪誤觸守衛保護（唔可以漏）。"""
    from PySide6.QtCore import Qt

    for name in ("_thinking_combo",):
        widget = getattr(panel, name)
        assert widget.focusPolicy() != Qt.FocusPolicy.WheelFocus, (
            f"{name} 未有滾輪守衛"
        )
