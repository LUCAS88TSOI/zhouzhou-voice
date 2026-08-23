# 州州語音 - 滾輪誤觸守衛
# 未聚焦嘅數值控件唔食滾輪，防止用戶捲設定頁時靜默改咗參數。

from __future__ import annotations

from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtWidgets import (
    QAbstractScrollArea,
    QAbstractSlider,
    QAbstractSpinBox,
    QApplication,
    QComboBox,
    QScrollBar,
    QWidget,
)

from utils.logger import get_logger

logger = get_logger("wheel_guard")

__all__ = ["WheelGuard", "install_wheel_guard"]

# 會被滾輪改值嘅控件類型
_TARGET_TYPES = (QAbstractSpinBox, QComboBox, QAbstractSlider)
# 捲軸本身**必須**食滾輪，唔可以裝守衛 —— QScrollBar 係 QAbstractSlider 子類，
# 唔排除就會：攔截 spin → 轉交 viewport → 捲動區交畀捲軸 → 又被攔截 → 無限遞迴。
_EXEMPT_TYPES = (QScrollBar,)


def _effective_focus(widget: QWidget) -> bool:
    """widget 本身或其內部子控件（例如可編輯 combo 嘅 QLineEdit）有冇 focus。"""
    if widget.hasFocus():
        return True
    focused = QApplication.focusWidget()
    return focused is not None and widget.isAncestorOf(focused)


def _scrollable_ancestor(widget: QWidget) -> QAbstractScrollArea | None:
    """搵最近嘅可捲動祖先，用嚟轉交被攔截嘅滾輪事件。"""
    parent = widget.parentWidget()
    while parent is not None:
        if isinstance(parent, QAbstractScrollArea):
            return parent
        parent = parent.parentWidget()
    return None


class WheelGuard(QObject):
    """事件過濾器：未聚焦時吞走滾輪，但唔阻止頁面捲動。

    Qt 預設 `QAbstractSpinBox` / `QComboBox` 用 `WheelFocus` —— 滑鼠經過就
    可以滾輪改值，仲會順手攞走 focus。用戶捲設定頁搵嘢嘅時候好易靜默改咗
    temperature、max_tokens、模型等等，改完自己都唔知（2026-08-23 回報）。

    行為：**要先撳一下**（或 Tab 到）該控件先可以用滾輪微調；未聚焦時滾輪
    交返畀可捲動祖先，設定頁照樣捲得郁 —— 唔會變成一格「捲唔到」嘅死區。
    """

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._forwarding = False

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:
        if event.type() != QEvent.Type.Wheel:
            return False
        if self._forwarding:
            # 轉交途中又兜返嚟：吞咗佢。寧可少捲一下，都唔可以靜默改值，
            # 更加唔可以無限遞迴炸 stack。
            return True
        if not isinstance(obj, QWidget) or _effective_focus(obj):
            return False  # 已聚焦：維持 Qt 原生行為

        area = _scrollable_ancestor(obj)
        if area is not None:
            self._forwarding = True
            try:
                QApplication.sendEvent(area.viewport(), event)
            finally:
                self._forwarding = False
        return True  # 已處理：唔好交畀控件改值


def install_wheel_guard(root: QWidget) -> int:
    """為 root 下所有數值控件裝上守衛，回傳裝咗幾多個。

    用 `findChildren` 遞迴掃描，唔逐個手動列 —— 日後新增欄位自動受保護，
    唔會漏（漏咗嘅症狀係「靜默改值」，肉眼查唔到）。

    只覆蓋呼叫時已存在嘅控件；之後動態新增嘅要自行再呼叫一次。
    """
    guard = WheelGuard(root)          # parent 住 root，保證唔會被 GC 收走
    count = 0
    for widget in root.findChildren(QWidget):
        if not isinstance(widget, _TARGET_TYPES):
            continue
        if isinstance(widget, _EXEMPT_TYPES):
            continue
        # WheelFocus → StrongFocus：滾輪唔再攞 focus，撳／Tab 先會
        widget.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        widget.installEventFilter(guard)
        count += 1
    logger.info("滾輪誤觸守衛已套用: %d 個控件", count)
    return count
