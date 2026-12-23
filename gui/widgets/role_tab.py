# 州州語音 - 角色管理頁籤
# 提供 LLM 角色的瀏覽、新增、複製、刪除和提示詞編輯功能。
# 內建角色的提示詞也可編輯，修改存入 builtin_overrides。

from __future__ import annotations

import uuid
from typing import Any, Dict, Sequence

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from gui.widgets.unsaved import ask_unsaved
from utils.logger import get_logger

logger = get_logger("role_tab")


class RoleTab(QWidget):
    """
    角色管理頁籤 — 顯示所有角色（內建 + 自訂），支援編輯提示詞。

    內建角色：提示詞可編輯（修改存入 builtin_overrides），
    名稱和行為選項唯讀。提供「恢復預設」按鈕。
    自訂角色：所有欄位可自由編輯和刪除。

    Signals:
        role_changed(str) — 當前選中的角色 ID 變更時發射
    """

    role_changed = Signal(str)

    # ─── 初始化 ──────────────────────────────────────────

    def __init__(
        self,
        active_role_id: str,
        custom_roles: Sequence[Dict[str, Any]],
        builtin_overrides: Dict[str, str] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)

        self._active_role_id = active_role_id

        # 深拷貝用戶自訂角色（避免修改原始資料）
        self._custom_roles: list[Dict[str, Any]] = [
            dict(r) for r in custom_roles
        ]

        # 內建角色的提示詞覆蓋（role_id → 修改後的 prompt）
        self._builtin_overrides: Dict[str, str] = dict(
            builtin_overrides or {}
        )

        # 未儲存變更偵測（U10）：角色提示詞動輒幾百字，切個角色作對照
        # 就被 setPlainText 蓋掉，零提示。_loaded_* 是「編輯框剛載入時」的
        # 快照，_loading 讓程式化重填（儲存後刷新清單）不觸發詢問。
        self._loaded_role_id: str = ""
        self._loaded_snapshot: tuple = ()
        self._loading: bool = False

        self._build_ui()
        self._refresh_role_list()

        # 選中當前使用的角色
        self._select_role_by_id(active_role_id)

        logger.info(
            "角色管理頁籤已建立，自訂角色數: %d, 內建覆蓋數: %d",
            len(self._custom_roles),
            len(self._builtin_overrides),
        )

    # ─── UI 建構 ─────────────────────────────────────────

    def _build_ui(self) -> None:
        """建構完整的角色管理介面。"""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)

        # ── 頂部：角色選擇 + 操作按鈕 ──────────
        top_row = QHBoxLayout()

        top_row.addWidget(QLabel("角色："))
        self._role_combo = QComboBox(minimumWidth=180)
        self._role_combo.currentIndexChanged.connect(self._on_role_selected)
        top_row.addWidget(self._role_combo, stretch=1)

        self._btn_new = QPushButton("新增", clicked=self._on_new)
        self._btn_copy = QPushButton("複製", clicked=self._on_copy)
        self._btn_delete = QPushButton("刪除", clicked=self._on_delete)
        for button in (self._btn_new, self._btn_copy, self._btn_delete):
            button.setFixedWidth(60)
            top_row.addWidget(button)
        layout.addLayout(top_row)

        # ── 中間：角色詳情編輯 ─────────────────
        detail_group = QGroupBox("角色設定")
        detail_layout = QVBoxLayout(detail_group)

        # 名稱
        name_row = QFormLayout()
        self._name_input = QLineEdit(placeholderText='角色顯示名稱')
        name_row.addRow("名稱：", self._name_input)
        detail_layout.addLayout(name_row)

        # 系統提示詞
        prompt_label = QLabel("系統提示詞：")
        detail_layout.addWidget(prompt_label)

        self._prompt_edit = QPlainTextEdit(placeholderText='輸入 LLM 系統提示詞...', minimumHeight=150)
        detail_layout.addWidget(self._prompt_edit)

        # 選項
        options_row = QHBoxLayout()
        self._history_check = QCheckBox("啟用多輪對話記憶")
        self._hotword_check = QCheckBox("啟用熱詞校正")
        options_row.addWidget(self._history_check)
        options_row.addWidget(self._hotword_check)

        # 任何編輯都即時更新「儲存修改 *」標記（U10）
        self._name_input.textChanged.connect(lambda _: self._mark_dirty())
        self._prompt_edit.textChanged.connect(self._mark_dirty)
        self._history_check.toggled.connect(lambda _: self._mark_dirty())
        self._hotword_check.toggled.connect(lambda _: self._mark_dirty())
        options_row.addStretch()
        detail_layout.addLayout(options_row)

        # 內建角色提示（只有名稱和選項唯讀）
        self._builtin_hint_label = QLabel(
            "內建角色：提示詞可自由編輯，名稱和行為選項不可更改。"
        )
        self._builtin_hint_label.setStyleSheet(
            "color: #888; font-style: italic; padding: 4px;"
        )
        self._builtin_hint_label.setWordWrap(True)
        detail_layout.addWidget(self._builtin_hint_label)

        layout.addWidget(detail_group)

        # ── 重新潤色角色選擇 ────────────────────────
        repolish_row = QHBoxLayout()
        repolish_row.addWidget(QLabel("重新潤色角色："))
        self._repolish_role_combo = QComboBox(minimumWidth=180)
        repolish_row.addWidget(self._repolish_role_combo, stretch=1)
        repolish_row.addStretch()
        layout.addLayout(repolish_row)

        # ── 底部按鈕列 ────────────────────────
        bottom_row = QHBoxLayout()

        self._btn_restore = QPushButton("恢復預設提示詞")
        self._btn_restore.setFixedWidth(130)
        self._btn_restore.clicked.connect(self._on_restore_default)
        bottom_row.addWidget(self._btn_restore)

        bottom_row.addStretch()

        self._btn_save = QPushButton("儲存修改")
        self._btn_save.setFixedWidth(100)
        self._btn_save.clicked.connect(self._on_save_edits)
        bottom_row.addWidget(self._btn_save)

        layout.addLayout(bottom_row)

    # ─── 角色列表管理 ────────────────────────────────────

    def _refresh_role_list(self) -> None:
        """重新填充下拉選單（內建 + 自訂角色）。"""
        from llm.roles import get_all_roles

        self._role_combo.blockSignals(True)
        self._role_combo.clear()

        all_roles = get_all_roles(
            self._custom_roles,
            self._builtin_overrides,
        )
        for role_id, role_cfg, is_builtin in all_roles:
            display = role_cfg.name or role_id
            if is_builtin:
                # 標記已修改的內建角色
                if role_id in self._builtin_overrides:
                    display = f"{display}（已修改）"
                else:
                    display = f"{display}（內建）"
            self._role_combo.addItem(display, userData=role_id)

        self._role_combo.blockSignals(False)

    def _select_role_by_id(self, role_id: str) -> None:
        """選中指定 ID 的角色。"""
        for i in range(self._role_combo.count()):
            if self._role_combo.itemData(i) == role_id:
                self._role_combo.setCurrentIndex(i)
                self._on_role_selected(i)
                return
        # fallback: 選第一個
        if self._role_combo.count() > 0:
            self._role_combo.setCurrentIndex(0)
            self._on_role_selected(0)

    # ─── 未儲存變更（U10） ────────────────────────────────

    def _current_snapshot(self) -> tuple:
        """編輯區當前值，用來跟載入時的快照比對。"""
        return (
            self._name_input.text(),
            self._prompt_edit.toPlainText(),
            self._history_check.isChecked(),
            self._hotword_check.isChecked(),
        )

    def is_dirty(self) -> bool:
        """編輯區是否有未儲存的變更。"""
        if not self._loaded_role_id:
            return False
        return self._current_snapshot() != self._loaded_snapshot

    def _mark_dirty(self) -> None:
        """在「儲存修改」按鈕上標記未儲存狀態。"""
        self._btn_save.setText(
            "儲存修改 *" if self.is_dirty() else "儲存修改"
        )

    def _ask_unsaved_role(self) -> str:
        """問用戶未儲存的角色編輯要怎麼處理，回傳 save / discard / cancel。"""
        return ask_unsaved(self, f"角色「{self._loaded_role_id}」有未儲存的修改。", "切換角色會丟失這些修改。", "儲存修改")

    def _index_of(self, role_id: str) -> int:
        """在下拉選單中找出角色的位置；找不到回 -1。"""
        return self._role_combo.findData(role_id)

    def _restore_combo_to_loaded(self) -> None:
        """把下拉選單彈回目前編輯中的角色（用戶按了「取消」）。

        用 blockSignals 而非 _loading：這裡絕不能重填編輯區，否則
        「取消」反而把用戶正在寫的內容洗掉，比不問還糟。
        """
        index = self._index_of(self._loaded_role_id)
        if index < 0:
            return
        blocked = self._role_combo.blockSignals(True)
        try:
            self._role_combo.setCurrentIndex(index)
        finally:
            self._role_combo.blockSignals(blocked)

    def _on_role_selected(self, index: int) -> None:
        """當用戶切換角色時，載入該角色的資訊到編輯區。"""
        if index < 0:
            return

        role_id = self._role_combo.itemData(index)
        if role_id is None:
            return

        # 切走前先問，別讓幾百字的提示詞靜默蒸發（U10）。
        # _loading 期間是程式化重填（儲存後刷新清單），不可再問，否則遞歸。
        if (
            not self._loading
            and self._loaded_role_id
            and role_id != self._loaded_role_id
            and self.is_dirty()
        ):
            choice = self._ask_unsaved_role()
            if choice == "cancel":
                self._restore_combo_to_loaded()
                return
            if choice == "save":
                # 存回「正在編輯的那個角色」，不是下拉選單現在指的那個 ——
                # 此刻 currentData() 已經是目標角色了，用它會把 A 的內容
                # 寫進 B，而且 _select_role_by_id 會再觸發一次詢問 → 遞歸
                self._save_editor_to(self._loaded_role_id)
                self._loading = True
                try:
                    self._refresh_role_list()
                    target = self._index_of(role_id)
                    if target >= 0:
                        self._role_combo.setCurrentIndex(target)
                finally:
                    self._loading = False

        self._load_role_into_editor(role_id)

    def _find_role(self, role_id: str):
        from llm.roles import get_all_roles

        roles = get_all_roles(self._custom_roles, self._builtin_overrides)
        return next((cfg for rid, cfg, _ in roles if rid == role_id), None)

    def _load_role_into_editor(self, role_id: str) -> None:
        """把指定角色填進編輯區並重設髒標記。"""
        from llm.roles import BUILTIN_ROLES

        is_builtin = role_id in BUILTIN_ROLES
        role_cfg = self._find_role(role_id)
        if role_cfg is None:
            return

        # 填入資訊
        self._name_input.setText(role_cfg.name)
        self._prompt_edit.setPlainText(role_cfg.system_prompt)
        self._history_check.setChecked(role_cfg.enable_history)
        self._hotword_check.setChecked(role_cfg.enable_hotwords)

        # 內建角色只可改提示詞。
        self._name_input.setReadOnly(is_builtin)
        self._prompt_edit.setReadOnly(False)
        for control in (self._history_check, self._hotword_check, self._btn_delete):
            control.setEnabled(not is_builtin)
        self._btn_save.setEnabled(True)
        self._btn_restore.setVisible(is_builtin)
        self._builtin_hint_label.setVisible(is_builtin)

        self._active_role_id = role_id
        self._loaded_role_id = role_id
        self._loaded_snapshot = self._current_snapshot()
        self._mark_dirty()
        self.role_changed.emit(role_id)

    # ─── 操作按鈕 ────────────────────────────────────────

    def _create_role(self, name: str, prompt: str = "", history: bool = False, hotwords: bool = True) -> None:
        new_id = f"custom_{uuid.uuid4().hex[:8]}"
        self._custom_roles.append({
            "id": new_id, "name": name, "system_prompt": prompt,
            "enable_history": history, "enable_hotwords": hotwords,
        })
        self._refresh_role_list()
        self._select_role_by_id(new_id)
        logger.info("新增自訂角色: %s", new_id)

    def _on_new(self) -> None:
        self._create_role("新角色")

    def _on_copy(self) -> None:
        current_id = self._role_combo.currentData()
        source = self._find_role(current_id) if current_id is not None else None
        if source is not None:
            self._create_role(f"{source.name}（副本）", source.system_prompt, source.enable_history, source.enable_hotwords)

    def _on_delete(self) -> None:
        """刪除當前選中的自訂角色。"""
        from llm.roles import BUILTIN_ROLES

        current_id = self._role_combo.currentData()
        if current_id is None or current_id in BUILTIN_ROLES:
            return

        reply = QMessageBox.question(
            self,
            "確認刪除",
            f"確定要刪除角色「{self._name_input.text()}」嗎？此操作無法復原。",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )

        if reply != QMessageBox.StandardButton.Yes:
            return

        self._custom_roles = [
            r for r in self._custom_roles if r.get("id") != current_id
        ]
        self._refresh_role_list()

        # 如果刪除的是正在使用的角色，切回 default
        if self._active_role_id == current_id:
            self._select_role_by_id("default")

        logger.info("刪除自訂角色: %s", current_id)

    def _save_editor_to(self, target_id: str) -> None:
        """把編輯區內容寫回指定角色（內建 → overrides / 自訂 → custom_roles）。

        target_id 必須明確傳入：切換角色途中選「儲存」時，下拉選單已經
        指向新角色了，用 currentData() 會把舊角色的內容寫進新角色。
        """
        from llm.roles import BUILTIN_ROLES

        if not target_id:
            return

        if target_id in BUILTIN_ROLES:
            # 內建角色：只存提示詞到 overrides
            self._builtin_overrides[target_id] = self._prompt_edit.toPlainText()
            logger.info("內建角色提示詞已修改: %s", target_id)
        else:
            # 自訂角色：存全部欄位
            for role in self._custom_roles:
                if role.get("id") == target_id:
                    role["name"] = (
                        self._name_input.text().strip() or target_id
                    )
                    role["system_prompt"] = self._prompt_edit.toPlainText()
                    role["enable_history"] = self._history_check.isChecked()
                    role["enable_hotwords"] = self._hotword_check.isChecked()
                    break
            logger.info("自訂角色已儲存: %s", target_id)

        # 存過就不再是「未儲存」
        self._loaded_snapshot = self._current_snapshot()
        self._mark_dirty()

    def _on_save_edits(self) -> None:
        """「儲存修改」按鈕：存回當前編輯中的角色並刷新清單。"""
        current_id = self._loaded_role_id or self._role_combo.currentData()
        if not current_id:
            return

        self._save_editor_to(current_id)

        # 重新整理下拉選單（名稱/狀態可能變了）。
        # _loading 期間跳過髒檢查：這是程式化重填，再問一次會無限遞歸。
        self._loading = True
        try:
            self._refresh_role_list()
        finally:
            self._loading = False
        self._select_role_by_id(current_id)

    def _on_restore_default(self) -> None:
        """恢復內建角色的預設提示詞。"""
        from llm.roles import BUILTIN_ROLES, get_builtin_prompt

        current_id = self._role_combo.currentData()
        if current_id is None or current_id not in BUILTIN_ROLES:
            return

        reply = QMessageBox.question(
            self,
            "恢復預設",
            f"確定要將角色提示詞恢復為預設值嗎？\n你的修改將會被覆蓋。",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )

        if reply != QMessageBox.StandardButton.Yes:
            return

        # 移除 override
        self._builtin_overrides.pop(current_id, None)

        # 重新載入原始提示詞
        original_prompt = get_builtin_prompt(current_id)
        self._prompt_edit.setPlainText(original_prompt)

        self._refresh_role_list()
        self._select_role_by_id(current_id)
        logger.info("內建角色已恢復預設: %s", current_id)

    # ─── 公開方法（供 SettingsDialog 讀取） ──────────────

    def get_active_role_id(self) -> str:
        """取得當前選中的角色 ID。"""
        return self._active_role_id

    def get_custom_roles(self) -> list[Dict[str, Any]]:
        """取得所有自訂角色的資料（用於存入 config）。"""
        from llm.roles import BUILTIN_ROLES

        # 先把當前編輯中的自訂角色內容存回
        current_id = self._role_combo.currentData()
        if current_id and current_id not in BUILTIN_ROLES:
            for role in self._custom_roles:
                if role.get("id") == current_id:
                    role["name"] = (
                        self._name_input.text().strip() or current_id
                    )
                    role["system_prompt"] = self._prompt_edit.toPlainText()
                    role["enable_history"] = self._history_check.isChecked()
                    role["enable_hotwords"] = self._hotword_check.isChecked()
                    break

        return [dict(r) for r in self._custom_roles]

    def get_builtin_overrides(self) -> Dict[str, str]:
        """取得所有內建角色的提示詞修改（用於存入 config）。"""
        from llm.roles import BUILTIN_ROLES

        # 如果當前正在編輯內建角色，先存回
        current_id = self._role_combo.currentData()
        if current_id and current_id in BUILTIN_ROLES:
            self._builtin_overrides[current_id] = (
                self._prompt_edit.toPlainText()
            )

        return dict(self._builtin_overrides)

    # ─── 重新潤色角色 ────────────────────────────────────

    def refresh_repolish_role_combo(self, selected_role: str = "") -> None:
        """刷新重新潤色角色下拉選單。"""
        from llm.roles import get_all_roles

        self._repolish_role_combo.blockSignals(True)
        self._repolish_role_combo.clear()
        self._repolish_role_combo.addItem("與主角色相同", "")

        all_roles = get_all_roles(
            self._custom_roles,
            self._builtin_overrides,
        )
        for role_id, role_cfg, is_builtin in all_roles:
            display = role_cfg.name or role_id
            prefix = "（內建）" if is_builtin else "（自訂）"
            self._repolish_role_combo.addItem(f"{display}{prefix}", role_id)

        # 設置選中項
        if selected_role:
            idx = self._repolish_role_combo.findData(selected_role)
            if idx >= 0:
                self._repolish_role_combo.setCurrentIndex(idx)
        else:
            self._repolish_role_combo.setCurrentIndex(0)

        self._repolish_role_combo.blockSignals(False)

    def get_repolish_role(self) -> str:
        """取得選中的重新潤色角色 ID。"""
        return self._repolish_role_combo.currentData() or ""
