"""
GUI 層：重新潤色參數群組嘅讀寫、可見性、重置（Feature 2）。

揀咗獨立重新潤色供應商之後，呢組生成參數係獨立可調（同主服務商一模一樣）。
「與主服務商相同」時隱藏成組。
"""
from __future__ import annotations

import os
import sys
from dataclasses import replace

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from utils.config import AppConfig

_REPO_KEY = "siliconflow"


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


def _set_repolish_ui(panel) -> None:
    """把 repolish 參數 UI 設成非預設值，供讀取測試。"""
    panel._repolish_temperature_spin.setValue(0.7)
    panel._repolish_max_tokens_spin.setValue(2048)
    panel._repolish_top_p_spin.setValue(0.9)
    panel._repolish_freq_penalty_spin.setValue(0.5)
    panel._repolish_pres_penalty_spin.setValue(0.2)
    panel._repolish_do_sample_check.setChecked(False)
    panel._repolish_thinking_combo.setCurrentIndex(
        panel._repolish_thinking_combo.findData("high")
    )
    panel._repolish_extra_params_edit.setText('{"top_k": 40}')


def test_load_config_sets_repolish_params_ui(panel):
    cfg = replace(
        panel._config,
        llm=replace(
            panel._config.llm,
            repolish_provider=_REPO_KEY,
            repolish_temperature=0.7, repolish_max_tokens=2048,
            repolish_top_p=0.9, repolish_frequency_penalty=0.5,
            repolish_presence_penalty=0.2, repolish_do_sample=False,
            repolish_thinking_depth="high",
            repolish_extra_params_json='{"top_k": 40}',
        ),
    )
    panel.load_config(cfg)

    assert panel._repolish_temperature_spin.value() == 0.7
    assert panel._repolish_max_tokens_spin.value() == 2048
    assert panel._repolish_top_p_spin.value() == 0.9
    assert panel._repolish_freq_penalty_spin.value() == 0.5
    assert panel._repolish_pres_penalty_spin.value() == 0.2
    assert panel._repolish_do_sample_check.isChecked() is False
    assert panel._repolish_thinking_combo.currentData() == "high"
    assert panel._repolish_extra_params_edit.text() == '{"top_k": 40}'


def test_get_config_reads_repolish_params_ui(panel):
    panel.load_config(replace(panel._config, llm=replace(
        panel._config.llm, repolish_provider=_REPO_KEY,
    )))
    _set_repolish_ui(panel)

    llm = panel.get_config().llm

    assert llm.repolish_temperature == 0.7
    assert llm.repolish_max_tokens == 2048
    assert llm.repolish_top_p == 0.9
    assert llm.repolish_frequency_penalty == 0.5
    assert llm.repolish_presence_penalty == 0.2
    assert llm.repolish_do_sample is False
    assert llm.repolish_thinking_depth == "high"
    assert llm.repolish_extra_params_json == '{"top_k": 40}'


def test_repolish_params_hidden_when_same_as_main(panel):
    """「與主服務商相同」→ 成組參數隱藏。"""
    panel.load_config(AppConfig())   # repolish_provider=""
    assert panel._repolish_params_widget.isHidden() is True


def test_repolish_params_visible_when_separate_provider(panel):
    cfg = replace(panel._config, llm=replace(
        panel._config.llm, repolish_provider=_REPO_KEY,
    ))
    panel.load_config(cfg)
    assert panel._repolish_params_widget.isHidden() is False


def test_repolish_reset_restores_defaults(panel, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    monkeypatch.setattr(
        QMessageBox, "question",
        staticmethod(lambda *a, **k: QMessageBox.StandardButton.Yes),
    )

    panel.load_config(replace(panel._config, llm=replace(
        panel._config.llm, repolish_provider=_REPO_KEY,
    )))
    _set_repolish_ui(panel)

    panel._on_reset_repolish_params()

    assert panel._repolish_temperature_spin.value() == 0.3
    assert panel._repolish_max_tokens_spin.value() == 1024
    assert panel._repolish_top_p_spin.value() == 1.0
    assert panel._repolish_freq_penalty_spin.value() == 0.0
    assert panel._repolish_pres_penalty_spin.value() == 0.0
    assert panel._repolish_do_sample_check.isChecked() is True
    assert panel._repolish_thinking_combo.currentData() == ""
    assert panel._repolish_extra_params_edit.text() == ""


def test_wheel_guard_covers_repolish_spinboxes(panel):
    from PySide6.QtCore import Qt

    for name in (
        "_repolish_temperature_spin", "_repolish_max_tokens_spin",
        "_repolish_top_p_spin", "_repolish_thinking_combo",
    ):
        widget = getattr(panel, name)
        assert widget.focusPolicy() != Qt.FocusPolicy.WheelFocus, (
            f"{name} 未有滾輪守衛"
        )


def test_repolish_has_test_connection_button(panel):
    """重潤色區要有「測試連接」按鈕 —— 與主服務商可編輯事項一致（用戶回報：
    「重新潤色中無法進行測試」）。"""
    assert panel._repolish_test_btn is not None
    assert panel._repolish_test_btn.text().startswith("測試連接")


def test_repolish_test_connection_uses_repolish_provider_fields(panel, monkeypatch):
    """「重新潤色測試連接」要用重潤色供應商嘅 URL／Key／Model（唔係主服務商）。"""
    from dataclasses import replace

    from llm import provider as prov_mod

    # 重潤色供應商係獨立嘅 siliconflow（同主服務商唔同 model）
    cfg = replace(
        panel._config,
        llm=replace(
            panel._config.llm,
            repolish_provider=_REPO_KEY,
            repolish_model="Pro/deepseek-ai/DeepSeek-V4",
        ),
    )
    panel.load_config(cfg)
    # 模擬重潤色 fields widget 內嘅輸入（測試連接直接由呢啲欄讀）
    panel._repolish_model_input.setCurrentText("Pro/deepseek-ai/DeepSeek-V4")
    panel._repolish_api_url_input.setText("https://api.siliconflow.cn/v1")
    panel._repolish_api_key_input.setText("測試Key")

    captured: dict = {}

    class _FakeClient:
        def __init__(self, provider, **kw) -> None:
            captured["provider"] = provider

        def test_connection(self, timeout=10):
            return True, "連接成功", 0.5

    monkeypatch.setattr(prov_mod, "ProviderInfo", lambda **k: k)
    monkeypatch.setattr(
        "llm.client.LLMClient", _FakeClient,
    )

    # QTimer.singleShot 喺 pytest 冇 event loop 唔會喺 assert 前觸發，
    # 故直接呼底層 worker（同 _on_repolish_test_connection 嘅 50ms 延遲無關）
    panel._run_repolish_test(
        "https://api.siliconflow.cn/v1", "測試Key", "Pro/deepseek-ai/DeepSeek-V4",
    )

    assert captured.get("provider") is not None, "測試連接必須建立 client"
    assert captured["provider"].get("api_key") == "測試Key", (
        "測試連接應該用重潤色供應商嘅 Key"
    )
    assert panel._repolish_test_result_label.text(), "測試結果要顯示"


def test_repolish_has_preview_button(panel):
    """重潤色區要有「預覽實際請求」按鈕 —— 同主服務商一致（B+A 方案：設定有
    冇生效，未發送前先睇得到）。"""
    assert panel._repolish_preview_btn is not None
    assert "預覽" in panel._repolish_preview_btn.text()


def test_repolish_preview_fields_reads_repolish_params(panel):
    """預覽要用重潤色參數群組嘅值（唔係主服務商值）。"""
    from dataclasses import replace

    panel.load_config(replace(panel._config, llm=replace(
        panel._config.llm, repolish_provider=_REPO_KEY,
    )))
    _set_repolish_ui(panel)

    llm = panel._preview_repolish_fields()

    assert llm.temperature == 0.7
    assert llm.max_tokens == 2048
    assert llm.top_p == 0.9
    assert llm.frequency_penalty == 0.5
    assert llm.presence_penalty == 0.2
    assert llm.do_sample is False
    assert llm.thinking_depth == "high"
    assert llm.extra_params_json == '{"top_k": 40}'
