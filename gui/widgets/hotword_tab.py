# 州州語音 - 熱詞管理頁籤
# 提供熱詞列表、替換規則、糾錯記錄的 CRUD 介面和參數調整。

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from hotword.rules import REGEX_PREFIX, validate_pattern
from utils.config import HotwordConfig
from utils.logger import get_logger

if TYPE_CHECKING:
    from hotword.manager import HotwordManager

logger = get_logger("hotword_tab")

# 無效規則的列表標記
_INVALID_MARK = "  ⚠ 規則無效，未生效"
_INVALID_COLOR = QColor("#d32f2f")


class HotwordTab(QWidget):
    """
    熱詞管理頁籤 — 提供熱詞、規則、糾錯的 CRUD 介面。

    使用子分頁切換三個列表，頂部顯示設定和統計。
    透過 HotwordManager 實例直接操作文件。
    """

    def __init__(
        self,
        config: HotwordConfig,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._manager: HotwordManager | None = None
        self._build_ui()
        self.load_config(config)

    # ─── UI 建構 ─────────────────────────────────────────

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)

        # ── 設定區 ────────────────────────────────
        settings_group = QGroupBox("熱詞設定")
        settings_layout = QVBoxLayout(settings_group)

        self._enabled_check = QCheckBox("啟用熱詞系統")
        settings_layout.addWidget(self._enabled_check)

        form = QFormLayout()

        self._threshold_spin = QDoubleSpinBox()
        self._threshold_spin.setRange(0.5, 1.0)
        self._threshold_spin.setSingleStep(0.05)
        self._threshold_spin.setDecimals(2)
        self._threshold_spin.setToolTip(
            "音素匹配門檻：越高越嚴格，越低越寬鬆。"
            "\n建議值 0.80–0.90"
        )
        form.addRow("匹配門檻：", self._threshold_spin)

        self._similar_spin = QDoubleSpinBox()
        self._similar_spin.setRange(0.3, 1.0)
        self._similar_spin.setSingleStep(0.05)
        self._similar_spin.setDecimals(2)
        self._similar_spin.setToolTip(
            "相似度門檻：用於提供 LLM 上下文提示。"
            "\n越低會提供更多提示詞"
        )
        form.addRow("相似門檻：", self._similar_spin)

        settings_layout.addLayout(form)

        self._stats_label = QLabel("統計：載入中...", styleSheet='color: #888; padding: 2px;')
        settings_layout.addWidget(self._stats_label)

        layout.addWidget(settings_group)

        # ── 子分頁 ────────────────────────────────
        self._sub_tabs = QTabWidget()

        self._sub_tabs.addTab(self._build_hotword_list_tab(), "熱詞列表")
        self._sub_tabs.addTab(self._build_rule_tab(), "替換規則")
        self._sub_tabs.addTab(self._build_rectify_tab(), "糾錯記錄")

        layout.addWidget(self._sub_tabs, stretch=1)

    @staticmethod
    def _list_editor(items, fields, add, remove, *, separator="", hint=None) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(4, 4, 4, 4)
        if hint is not None:
            layout.addWidget(hint)
        layout.addWidget(items, stretch=1)
        row = QHBoxLayout()
        for index, field in enumerate(fields):
            if index:
                label = QLabel(separator, alignment=Qt.AlignmentFlag.AlignCenter)
                label.setFixedWidth(16)
                row.addWidget(label)
            row.addWidget(field, stretch=1)
        fields[-1].returnPressed.connect(add)
        for title, width, action in (("新增", 60, add), ("刪除選中", 80, remove)):
            button = QPushButton(title)
            button.setFixedWidth(width)
            button.clicked.connect(action)
            row.addWidget(button)
        layout.addLayout(row)
        return page

    def _build_hotword_list_tab(self) -> QWidget:
        self._hotword_list = QListWidget()
        self._hotword_input = QLineEdit(placeholderText="輸入熱詞，例如：API")
        return self._list_editor(
            self._hotword_list, [self._hotword_input], self._on_add_hotword, self._on_remove_hotword,
        )

    def _build_rule_tab(self) -> QWidget:
        self._rule_hint_label = QLabel(
            f"預設為純文字比對（(笑)、C++、Node.js 都當字面處理）；"
            f"需要正則請在匹配詞前加 {REGEX_PREFIX} 前綴，例如 {REGEX_PREFIX}\\d+",
            wordWrap=True, styleSheet="color: #888; padding: 2px;",
        )
        self._rule_list = QListWidget()
        self._rule_pattern_input = QLineEdit(placeholderText=f"匹配詞，例如：愛皮愛（正則加 {REGEX_PREFIX} 前綴）")
        self._rule_replace_input = QLineEdit(placeholderText="替換為，例如：API")
        return self._list_editor(
            self._rule_list, [self._rule_pattern_input, self._rule_replace_input],
            self._on_add_rule, self._on_remove_rule, separator="=", hint=self._rule_hint_label,
        )

    def _build_rectify_tab(self) -> QWidget:
        self._rectify_list = QListWidget()
        self._rectify_wrong_input = QLineEdit(placeholderText="錯誤詞，例如：語音識別")
        self._rectify_right_input = QLineEdit(placeholderText="正確詞，例如：語音辨識")
        return self._list_editor(
            self._rectify_list, [self._rectify_wrong_input, self._rectify_right_input],
            self._on_add_rectify, self._on_remove_rectify, separator="→",
        )

    # ─── CRUD 操作 ────────────────────────────────────────

    def _on_add_hotword(self) -> None:
        word = self._hotword_input.text().strip()
        if not word or self._manager is None:
            return
        self._manager.add_hotword(word)
        self._hotword_input.clear()
        self._refresh_lists()

    def _on_remove_hotword(self) -> None:
        item = self._hotword_list.currentItem()
        if item is None or self._manager is None:
            return
        self._manager.remove_hotword(item.text())
        self._refresh_lists()

    def _on_add_rule(self) -> None:
        pattern = self._rule_pattern_input.text().strip()
        replacement = self._rule_replace_input.text().strip()
        if not pattern or not replacement or self._manager is None:
            return

        # 只有 re: 前綴的規則才會被當正則，編譯不過就拒絕新增
        error = validate_pattern(pattern)
        if error is not None:
            logger.warning("拒絕新增無效規則: %s — %s", pattern, error)
            QMessageBox.warning(
                self, "規則無效",
                f"無法新增這條規則：\n\n{pattern}\n\n{error}",
            )
            return

        self._manager.add_rule(pattern, replacement)
        self._rule_pattern_input.clear()
        self._rule_replace_input.clear()
        self._refresh_lists()

    def _on_remove_rule(self) -> None:
        item = self._rule_list.currentItem()
        if item is None or self._manager is None:
            return
        # 無效規則的顯示文字帶警告後綴，刪除必須用 UserRole 存的原始行
        line = item.data(Qt.ItemDataRole.UserRole) or item.text()
        self._manager.remove_rule(str(line))
        self._refresh_lists()

    def _on_add_rectify(self) -> None:
        wrong = self._rectify_wrong_input.text().strip()
        right = self._rectify_right_input.text().strip()
        if not wrong or not right or self._manager is None:
            return
        self._manager.add_rectify(wrong, right)
        self._rectify_wrong_input.clear()
        self._rectify_right_input.clear()
        self._refresh_lists()

    def _on_remove_rectify(self) -> None:
        item = self._rectify_list.currentItem()
        if item is None or self._manager is None:
            return
        self._manager.remove_rectify(item.text())
        self._refresh_lists()

    # ─── 列表刷新 ─────────────────────────────────────────

    def _set_crud_enabled(self, enabled: bool) -> None:
        """啟用／停用三個子分頁的輸入框與按鈕。

        manager 為 None 時六個 CRUD 全部靜默 return，按「新增」連輸入框的字
        都不會被清掉，零回饋。直接 disable 讓死狀態一眼可見（R14）。
        勾選框與閾值不在此列——使用者正是要靠它們把熱詞開回來。
        """
        for widget in self.findChildren(QLineEdit):
            widget.setEnabled(enabled)
        for widget in self.findChildren(QPushButton):
            widget.setEnabled(enabled)

    def _refresh_lists(self) -> None:
        """從 HotwordManager 讀取文件內容刷新所有列表。"""
        self._set_crud_enabled(self._manager is not None)

        if self._manager is None:
            self._hotword_list.clear()
            self._rule_list.clear()
            self._rectify_list.clear()
            self._stats_label.setText(
                "熱詞系統未啟用 — 請勾選上方「啟用熱詞校正」並按儲存"
            )
            self._stats_label.setStyleSheet("color: #d32f2f; padding: 2px;")
            return

        self._stats_label.setStyleSheet("")

        self._hotword_list.clear()
        self._hotword_list.addItems(self._manager.get_hotwords())

        self._rule_list.clear()
        invalid = self._invalid_rule_map()
        for rule in self._manager.get_rules():
            reason = invalid.get(rule.strip())
            item = QListWidgetItem(rule if reason is None else rule + _INVALID_MARK)
            item.setData(Qt.ItemDataRole.UserRole, rule)
            if reason is not None:
                item.setForeground(_INVALID_COLOR)
                item.setToolTip(reason)
            self._rule_list.addItem(item)

        self._rectify_list.clear()
        self._rectify_list.addItems(self._manager.get_rectify_pairs())

        self._update_stats()

    def _invalid_rule_map(self) -> dict[str, str]:
        """向 RuleEngine 取無效規則：{原始規則行: 錯誤訊息}。取不到時視為無。"""
        engine = getattr(self._manager, "_rule_engine", None)
        try:
            return {line.strip(): msg for line, msg in getattr(engine, "invalid_rules", ())}
        except (TypeError, ValueError) as err:
            logger.warning("讀取無效規則清單失敗: %s", err)
            return {}

    def _update_stats(self) -> None:
        """更新統計標籤。"""
        if self._manager is None:
            return
        invalid_count = len(self._invalid_rule_map())
        invalid_note = f"（{invalid_count} 條無效）" if invalid_count else ""
        self._stats_label.setText(
            f"統計：{self._manager.hotword_count} 個熱詞, "
            f"{self._manager.rule_count} 條規則{invalid_note}, "
            f"{self._manager.rectify_count} 條糾錯"
        )

    # ─── 公開方法 ─────────────────────────────────────────

    def set_manager(self, manager: HotwordManager | None) -> None:
        """設定 HotwordManager 引用並刷新列表。"""
        self._manager = manager
        self._refresh_lists()

    def load_config(self, config: HotwordConfig) -> None:
        """從 HotwordConfig 載入 UI 值。"""
        self._enabled_check.setChecked(config.enabled)
        self._threshold_spin.setValue(config.threshold)
        self._similar_spin.setValue(config.similar_threshold)

    def get_hotword_config(self) -> HotwordConfig:
        """從 UI 讀取 HotwordConfig。"""
        return HotwordConfig(
            enabled=self._enabled_check.isChecked(),
            threshold=self._threshold_spin.value(),
            similar_threshold=self._similar_spin.value(),
        )
