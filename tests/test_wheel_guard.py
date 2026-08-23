"""
滾輪誤觸防護：未聚焦嘅數值控件唔可以被滾輪改值。

用戶回報（2026-08-23）：捲設定頁搵嘢嘅時候，滑鼠經過 temperature／模型下拉
就會靜默改咗個值 —— 改完自己都唔知，之後成個潤色行為變晒都查唔到原因。
Qt 預設 `QAbstractSpinBox` / `QComboBox` 用 `WheelFocus`，經過即可滾輪改值。

要求：**先撳一下**先可以用滾輪微調；未聚焦時滾輪要交返畀頁面捲動，
唔可以變成一格捲唔郁嘅死區。
"""

from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from utils.config import AppConfig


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


def _wheel(widget, delta: int = 120):
    """向 widget 送一個滾輪事件（模擬滑鼠喺上面碌）。"""
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtGui import QWheelEvent
    from PySide6.QtWidgets import QApplication

    pos = QPointF(widget.rect().center())
    event = QWheelEvent(
        pos,
        QPointF(widget.mapToGlobal(widget.rect().center())),
        QPoint(0, delta),
        QPoint(0, delta),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    QApplication.sendEvent(widget, event)


# ─── 核心行為 ──────────────────────────────────────────────

def test_unfocused_spinbox_ignores_wheel(panel):
    """未聚焦：碌滾輪唔可以改值 —— 呢個就係用戶中招嘅情境。"""
    spin = panel._temperature_spin
    spin.clearFocus()
    before = spin.value()

    _wheel(spin)

    assert spin.value() == before, (
        "未聚焦嘅 spinbox 仍然被滾輪改咗值（用戶捲設定頁時會靜默改參數）"
    )


def test_focused_spinbox_still_accepts_wheel(panel):
    """撳咗之後照樣可以用滾輪微調 —— 唔可以連正常用法都封死。"""
    from PySide6.QtWidgets import QApplication

    panel.show()
    QApplication.processEvents()
    spin = panel._temperature_spin
    spin.setValue(0.5)
    spin.setFocus()
    QApplication.processEvents()
    if not spin.hasFocus():
        panel.hide()
        pytest.skip("此環境攞唔到真實 focus（無頭桌面），跳過")
    before = spin.value()

    _wheel(spin)
    after = spin.value()
    panel.hide()

    assert after != before, "聚焦後滾輪都改唔到值，微調功能被封死"


def test_unfocused_combobox_ignores_wheel(panel):
    """下拉選單同樣要保護 —— 誤觸換走模型／服務商比改數字更難察覺。"""
    combo = panel._model_input
    if combo.count() < 2:
        combo.addItems(["model-a", "model-b"])
    combo.setCurrentIndex(0)
    combo.clearFocus()

    _wheel(combo)

    assert combo.currentIndex() == 0, "未聚焦嘅下拉被滾輪換咗選項"


def test_wheel_focus_policy_removed(panel):
    """FocusPolicy 唔可以再係 WheelFocus，否則滾輪會順手搶 focus。"""
    from PySide6.QtCore import Qt

    for name in ("_temperature_spin", "_max_tokens_spin", "_model_input"):
        widget = getattr(panel, name)
        assert widget.focusPolicy() != Qt.FocusPolicy.WheelFocus, (
            f"{name} 仍然係 WheelFocus：碌一碌就攞走 focus 再改值"
        )


def test_guard_covers_every_numeric_widget(panel):
    """遞迴覆蓋，唔可以靠人手逐個列（漏一個＝靜默改值，肉眼查唔到）。"""
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QAbstractSlider, QAbstractSpinBox, QComboBox

    targets = [
        w for w in panel.findChildren(object)
        if isinstance(w, (QAbstractSpinBox, QComboBox, QAbstractSlider))
    ]
    assert targets, "搵唔到任何數值控件，測試本身有問題"

    unprotected = [
        w for w in targets if w.focusPolicy() == Qt.FocusPolicy.WheelFocus
    ]
    assert not unprotected, f"{len(unprotected)} 個控件未受保護"


def test_scrolling_page_still_works(qapp, tmp_path, monkeypatch):
    """未聚焦時滾輪要交返畀捲動區，唔可以令控件變成捲唔郁嘅死區。"""
    from PySide6.QtWidgets import QScrollArea, QSpinBox, QVBoxLayout, QWidget

    from gui.widgets.wheel_guard import install_wheel_guard

    area = QScrollArea()
    inner = QWidget()
    layout = QVBoxLayout(inner)
    spins = [QSpinBox() for _ in range(40)]
    for s in spins:
        s.setRange(0, 100)
        layout.addWidget(s)
    area.setWidget(inner)
    area.setWidgetResizable(True)
    area.resize(200, 150)
    area.show()

    install_wheel_guard(area)

    bar = area.verticalScrollBar()
    bar.setValue(0)
    target = spins[3]
    target.clearFocus()
    before_value = target.value()

    _wheel(target, delta=-120)

    assert target.value() == before_value, "未聚焦仍然被改值"
    assert bar.value() > 0, "滾輪被食晒，設定頁變成捲唔郁"

    area.deleteLater()
