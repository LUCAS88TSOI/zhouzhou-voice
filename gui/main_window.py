"""
CC語音 - 主視窗

提供主應用視窗，內含兩個頁面（QStackedWidget）：
  - 頁面 0（語音頁）：狀態列、識別結果、進度條、版本號
  - 頁面 1（設定頁）：SettingsPanel + 返回/儲存按鈕

按右上角 ⚙ 按鈕或托盤「設置」可切換到設定頁。
設定頁按「儲存」發出 settings_save_requested 信號，由 VoiceApp 接收並套用。

用法：
    window = MainWindow(app_controller=voice_app)
    window.show()
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Optional

from PySide6.QtCore import QSettings, QSize, Qt, QTimer, Signal, Slot
from PySide6.QtGui import QCloseEvent, QDragEnterEvent, QDropEvent, QFont, QIcon, QResizeEvent
from PySide6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QProgressBar,
    QPushButton,
    QStackedWidget,
    QTextEdit,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from gui.tray_icon import VoiceTrayIcon
from gui.widgets.unsaved import ask_unsaved
from utils.config import merge_live_indicator_position
from utils.logger import get_logger

if TYPE_CHECKING:
    from app.app import VoiceApp
    from gui.recording_indicator import RecordingIndicator

logger = get_logger("main_window")

# 圖標路徑（統一路徑解析）
from utils.paths import APP_DATA_DIR, APP_VERSION, ICON_PATH as _ICON_PATH

# 顯示結果的最大行數（超過時裁剪舊內容）
_MAX_RESULT_LINES = 20

# 狀態文字對應
# 語義區分：
#   STATUS_READY  — 空閒/清理結束（不顯示浮窗完成態）
#   STATUS_DONE   — 明確成功完成（綠色浮窗短暫顯示後隱藏）
#   STATUS_FAILED — 明確失敗（直接隱藏浮窗，避免誤導為成功）
STATUS_READY = "就緒"
STATUS_DONE = "完成"
STATUS_FAILED = "失敗"
STATUS_RECORDING = "錄音中..."
STATUS_RECOGNIZING = "識別中..."
STATUS_PROCESSING = "處理中..."
STATUS_CORRECTING = "校正中..."
STATUS_POLISHING = "潤色中..."
STATUS_LLM = "LLM 處理中..."

# QStackedWidget 頁面索引
_PAGE_VOICE = 0
_PAGE_SETTINGS = 1
_PAGE_TRANSCRIBE = 2

# 錄音中不允許開設定頁的狀態集合（含完整流水線狀態）
_BUSY_STATUSES = {
    STATUS_RECORDING, STATUS_RECOGNIZING, STATUS_PROCESSING,
    STATUS_CORRECTING, STATUS_POLISHING, STATUS_LLM,
}

# 完成態浮窗顯示時長（毫秒），結束後自動隱藏
_DONE_HIDE_DELAY_MS = 800

# 設定頁淺色主題樣式（避免繼承 Windows 深色模式）
_SETTINGS_STYLESHEET = (
    "QWidget { background-color: #ffffff; color: #333333; }"
    "QTabWidget::pane { border: 1px solid #d0d0d0; background-color: #ffffff; }"
    "QTabBar::tab { background-color: #f5f5f5; color: #555555; padding: 5px 10px;"
    "               border: 1px solid #d0d0d0; border-bottom: none;"
    "               border-top-left-radius: 3px; border-top-right-radius: 3px; }"
    "QTabBar::tab:selected { background-color: #ffffff; color: #333333; }"
    "QTabBar::tab:hover { background-color: #ebebeb; }"
    "QLineEdit, QTextEdit, QTextBrowser { background-color: #fafafa; color: #333333;"
    "    border: 1px solid #d0d0d0; border-radius: 3px; padding: 3px 5px; }"
    "QComboBox { background-color: #fafafa; color: #333333;"
    "    border: 1px solid #d0d0d0; border-radius: 3px; padding: 3px 6px; }"
    "QSpinBox, QDoubleSpinBox { background-color: #fafafa; color: #333333;"
    "    border: 1px solid #d0d0d0; border-radius: 3px; }"
    "QCheckBox { color: #333333; }"
    "QLabel { color: #333333; background: transparent; }"
    "QGroupBox { color: #555555; border: 1px solid #d0d0d0;"
    "    border-radius: 4px; margin-top: 8px; padding-top: 4px; }"
    "QGroupBox::title { subcontrol-origin: margin; padding: 0 4px; color: #555555; }"
    "QPushButton { background-color: #f5f5f5; color: #333333;"
    "    border: 1px solid #d0d0d0; border-radius: 3px; padding: 4px 8px; }"
    "QPushButton:hover { background-color: #e8e8e8; }"
    "QScrollArea { background-color: #ffffff; border: none; }"
    "QScrollBar:vertical { background: #f0f0f0; width: 8px; border: none; }"
    "QScrollBar::handle:vertical { background: #c0c0c0; border-radius: 4px; min-height: 20px; }"
)


class MainWindow(QMainWindow):
    """
    CC語音主視窗。

    功能：
    - 語音頁：頂部狀態列 + ⚙ 按鈕、中央結果區、轉錄進度條、版本號
    - 設定頁：SettingsPanel（六頁籤）+ 返回 / 儲存按鈕
    - 支援拖放音視頻文件進行轉錄
    - 最小化 / 關閉時隱藏到系統托盤
    - 托盤「退出」→ 真正關閉

    Args:
        app_controller: VoiceApp 實例（可為 None，用於獨立測試）
    """

    # 拖放文件信號：發射 Path 列表和 FileConfig（第二參數為可選）
    files_dropped = Signal(list, object)  # list[Path], FileConfig | None

    # 設定儲存信號：發射新的 AppConfig，由 VoiceApp._apply_config 接收
    settings_save_requested = Signal(object)  # AppConfig

    # 錄音歷史重新處理信號（record_id, role_id）
    reprocess_requested = Signal(int, str)

    def __init__(self, app_controller: Optional[VoiceApp] = None) -> None:
        super().__init__()

        self._app_controller = app_controller
        self._force_quit: bool = False
        self._current_status: str = STATUS_READY

        self._version = APP_VERSION
        self._window_settings = QSettings(str(APP_DATA_DIR / "window.ini"), QSettings.Format.IniFormat)
        self._save_size_timer = QTimer(self, singleShot=True, interval=350, timeout=self._save_window_size)

        # 建構 UI
        self._setup_window()
        self._setup_tray()
        self._setup_ui()
        self._connect_tray_signals()

        # 啟用拖放
        self.setAcceptDrops(True)

        # 桌面錄音指示器
        self._recording_indicator = self._create_recording_indicator()
        # 浮窗「完成態」延遲隱藏定時器（重複狀態變更時自動取消）。
        # 單例重用：舊實作每次「完成」都 new 一個 QTimer(self)，Python 端置 None
        # 後 C++ 物件仍掛在 MainWindow 下，托盤常駐一日會累積幾百個 QObject。
        # timeout 接 MainWindow 的 slot 而非 widget 的方法，浮窗重建亦不會失效。
        self._indicator_hide_timer = QTimer(self, singleShot=True, timeout=self._hide_recording_indicator)
        # 進度條批次結束後的單一可取消隱藏定時器
        # （先前 QTimer.singleShot 不可取消，會在下一個檔案還在跑時誤藏）
        self._progress_hide_timer: Optional[QTimer] = None

        logger.info("主視窗已建立 (版本 %s)", self._version)

    # ─── 公開方法 ──────────────────────────────────────────

    @Slot(str)
    def append_result(self, text: str) -> None:
        """
        添加一條識別結果到文字區域（帶時間戳）。

        自動裁剪超過 _MAX_RESULT_LINES 的舊內容。

        Args:
            text: 識別結果文字
        """
        timestamp = datetime.now().strftime("%H:%M:%S")
        line = f"[{timestamp}] {text}"

        from html import escape as _html_escape
        self._text_area.append(_html_escape(line))
        self._trim_results()

        # 自動滾動到底部
        scrollbar = self._text_area.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())

        logger.debug("結果已添加: %s", text[:50])

    @Slot()
    def refresh_history(self) -> None:
        """外部通知新錄音已儲存，刷新歷史頁籤。"""
        if self._settings_panel is not None:
            self._settings_panel.refresh_history()

    @Slot(int, str, bool)
    def finish_history_reprocess(self, record_id: int, message: str, changed: bool) -> None:
        if self._settings_panel is not None:
            self._settings_panel._tab_history.finish_reprocess(record_id, message, changed)

    @Slot(str)
    def set_status(self, status: str) -> None:
        """
        更新狀態列文字，同步更新托盤提示。

        若設定頁正在顯示且狀態進入「錄音中」，自動切回語音頁。

        Args:
            status: 狀態描述（如 STATUS_READY、STATUS_RECORDING 等）
        """
        prev, self._current_status = self._current_status, status
        self._status_label.setText(f"  {status}")
        self._tray.update_status(status)

        # 桌面錄音指示器：整流程持續顯示，依狀態切換顏色與文字
        if self._recording_indicator is not None:
            self._sync_indicator_state(status, prev)

        logger.debug("狀態更新: %s", status)

    @Slot(object)
    def set_hotword_manager(self, manager: object) -> None:
        """熱詞管理器被重建／關閉後同步給熱詞分頁（R14）。

        原本只有 _navigate_to_settings 會 set_manager，所以停用後再啟用時
        分頁一直握著 None，六個 CRUD 全部靜默失效。
        """
        panel = self._settings_panel
        if panel is None:
            return
        try:
            panel._tab_hotword.set_manager(manager)
            logger.info("熱詞分頁已同步 manager: %s", "已連接" if manager else "未連接")
        except Exception as err:
            logger.error("同步熱詞 manager 失敗: %s", err)

    @Slot(str)
    def notify_warning(self, message: str) -> None:
        """彈出托盤警告通知（潤色失敗等需用戶察覺的情況，唔好靜默）。"""
        if self._tray is not None:
            self._tray.show_message("CC語音", message)
        logger.warning("用戶提示: %s", message)

    def _sync_indicator_state(self, status: str, prev: str = "") -> None:
        """根據主視窗狀態同步浮窗顏色與文字。

        Args:
            status: 新狀態
            prev: 上一個狀態。由空閒 / 完成 / 失敗進入流程狀態代表「新流程起點」，
                需強制重新定位到游標所在螢幕 —— 「完成」後浮窗有 800ms 延遲隱藏，
                期間開始新錄音時浮窗仍可見，不強制重算就會留在上一塊螢幕。

        語義：
          STATUS_DONE    → 綠色「完成」短暫顯示後隱藏
          STATUS_FAILED  → 直接隱藏（不再誤顯為成功綠色）
          STATUS_READY   → 直接隱藏（空閒狀態不展示 DONE）
          錄音中         → 紅
          識別/處理/校正/轉錄/分段 → 橙
          潤色 / LLM     → 藍
        """
        from gui.recording_indicator import (
            STATE_DONE, STATE_POLISHING, STATE_PROCESSING, STATE_RECORDING,
        )

        # 取消任何待執行的隱藏定時器（避免新狀態被舊定時器擦掉）
        self._cancel_indicator_hide_timer()

        if status == STATUS_DONE:
            self._recording_indicator.set_state(STATE_DONE, "完成")
            self._recording_indicator.show_recording()
            self._indicator_hide_timer.start(_DONE_HIDE_DELAY_MS)
            return

        if status in (STATUS_READY, STATUS_FAILED):
            # 空閒 / 失敗：直接隱藏浮窗，避免「失敗卻顯示綠色完成」
            self._recording_indicator.hide_recording()
            return

        if status == STATUS_RECORDING or status.startswith("錄音") or status == "已達錄音上限":
            self._recording_indicator.set_state(STATE_RECORDING, status)
        elif "潤色" in status or "LLM" in status:
            self._recording_indicator.set_state(STATE_POLISHING, status)
        elif any(kw in status for kw in ("識別", "處理", "校正", "轉錄", "分段")):
            self._recording_indicator.set_state(STATE_PROCESSING, status)
        else:
            # 未知狀態：直接隱藏
            self._recording_indicator.hide_recording()
            return

        self._recording_indicator.show_recording(
            force_reposition=prev in (STATUS_READY, STATUS_DONE, STATUS_FAILED, ""),
        )

    def _cancel_indicator_hide_timer(self) -> None:
        """停掉待執行的浮窗隱藏定時器（避免新狀態被舊定時器擦掉）。"""
        self._indicator_hide_timer.stop()

    @Slot()
    def _hide_recording_indicator(self) -> None:
        """完成態延遲隱藏定時器的接收端（浮窗可能已被重建或關閉）。"""
        if self._recording_indicator is not None:
            self._recording_indicator.hide_recording()

    def _create_recording_indicator(self) -> RecordingIndicator | None:
        """建立桌面錄音指示器。

        show_indicator 關閉時完全不建立（回 None，_sync_indicator_state 已有
        None 防護）。位置由 config 的 indicator_auto_center 決定模式：自動則
        不傳座標，交給 RecordingIndicator 貼齊游標所在螢幕底部中央。
        建立失敗時靜默回 None —— 浮窗是非關鍵功能，不可拖死語音流程。
        """
        try:
            ui_cfg = self._app_controller.config.ui if self._app_controller is not None else None
            if ui_cfg is not None and not ui_cfg.show_indicator:
                logger.info("設定已關閉桌面浮窗，不建立指示器")
                return None
            from gui.recording_indicator import RecordingIndicator
            saved = (
                None if ui_cfg is None or ui_cfg.indicator_auto_center
                else (ui_cfg.indicator_x, ui_cfg.indicator_y)
            )
            indicator = RecordingIndicator(saved_pos=saved)
            indicator.position_changed.connect(self._on_indicator_moved)
            indicator.auto_center_requested.connect(self._on_indicator_auto_center)
            indicator.abort_requested.connect(self._on_indicator_abort)
            return indicator
        except Exception as err:
            logger.error("無法建立錄音指示器: %s", err)
            return None

    @Slot(int, int)
    def _on_indicator_moved(self, x: int, y: int) -> None:
        """指示器被拖動後，通知 app_controller 儲存新位置。"""
        if self._app_controller is not None:
            self._app_controller.update_indicator_position(x, y)

    @Slot()
    def _on_indicator_auto_center(self) -> None:
        """浮窗偵測到自身座標失效並已自我修復 → 只需清掉 config 裡的壞座標。

        不通知 GUI：widget 早已歸位，再排一個 queued 的 move 會在浮窗顯示後
        才執行並重讀 QCursor.pos()，用戶剛好移動滑鼠就會見到浮窗跳屏。
        """
        if self._app_controller is not None:
            self._app_controller.reset_indicator_position(notify_gui=False)

    @Slot()
    def _on_indicator_abort(self) -> None:
        """浮窗「中斷」按鈕 → 要求 VoiceApp 取消所有流程並開啟設定頁。"""
        if self._app_controller is not None:
            self._app_controller.abort_current_flow()

    @Slot()
    def abort_to_settings(self) -> None:
        """浮窗「中斷」後跳到設定頁（由 VoiceApp._invoke_gui 排隊驅動）。

        先 set_status(READY) 解除 `_BUSY_STATUSES`，否則 `_navigate_to_settings`
        會拒絕開啟（錄音／識別／潤色進行中）。set_status 順手隱藏浮窗。
        """
        self.set_status(STATUS_READY)
        self.showNormal()
        self.activateWindow()
        self.raise_()
        self._navigate_to_settings()

    def _accept_flow_update(self, gen: int) -> bool:
        """Queued GUI command 只接受仍屬目前 generation 的流程。"""
        controller = self._app_controller
        return controller is None or not controller._flow_cancelled(gen)

    @Slot(str, int)
    def set_flow_status(self, status: str, gen: int) -> None:
        if self._accept_flow_update(gen):
            self.set_status(status)

    @Slot(str, int)
    def append_flow_result(self, text: str, gen: int) -> None:
        if self._accept_flow_update(gen):
            self.append_result(text)

    @Slot(str, int)
    def notify_flow_warning(self, text: str, gen: int) -> None:
        if self._accept_flow_update(gen):
            self.notify_warning(text)

    @Slot(int)
    def refresh_flow_history(self, gen: int) -> None:
        if self._accept_flow_update(gen):
            self.refresh_history()

    @Slot()
    def _on_indicator_reset_requested(self) -> None:
        """設定頁「重置浮窗到底部中央」→ 即時歸位並存檔（不等儲存按鈕）。"""
        if self._app_controller is not None:
            self._app_controller.reset_indicator_position()

    @Slot()
    def reset_recording_indicator(self) -> None:
        """外部（VoiceApp）要求浮窗歸位到底部中央。"""
        if self._recording_indicator is not None:
            self._recording_indicator.reset_to_auto_center()

    @Slot()
    def rebuild_recording_indicator(self) -> None:
        """show_indicator 設定變更 → 銷毀舊浮窗並依新設定重建（可能為 None）。"""
        self._cancel_indicator_hide_timer()
        old, self._recording_indicator = self._recording_indicator, None
        if old is not None:
            old.hide_recording()
            old.deleteLater()
        self._recording_indicator = self._create_recording_indicator()
        logger.info("桌面浮窗已重建（啟用=%s）", self._recording_indicator is not None)

    def force_close(self) -> None:
        """
        強制關閉視窗（跳過「隱藏到托盤」邏輯）。
        從托盤「退出」動作調用。
        """
        logger.info("強制關閉主視窗")
        self._force_quit = True
        # 浮窗是獨立 top-level widget（parent=None，否則會跟主視窗隱藏到托盤），
        # 不會隨主視窗關閉，錄音途中退出須顯式收掉，避免殘留在桌面
        self._cancel_indicator_hide_timer()
        if self._recording_indicator is not None:
            self._recording_indicator.hide_recording()
        self._tray.hide()
        self.close()

    # ─── 設定頁導航 ────────────────────────────────────────

    def show_settings_page(self) -> None:
        """
        顯示主視窗並切換到設定頁（供外部調用）。
        """
        self.showNormal()
        self.activateWindow()
        self.raise_()
        self._navigate_to_settings()

    @Slot()
    def show_asr_settings_page(self) -> None:
        """顯示設定頁並定位到語音識別分頁。"""
        self.show_settings_page()
        if self._settings_panel is not None:
            self._settings_panel.show_asr_tab()

    def _navigate_to_settings(self) -> None:
        """切換到設定頁。錄音/識別/LLM 進行中時拒絕。"""
        if self._current_status in _BUSY_STATUSES:
            self._tray.show_message("CC語音", "請等待目前操作完成再開啟設置")
            logger.warning("狀態 %s 下拒絕開啟設定頁", self._current_status)
            return

        # 刷新 SettingsPanel 為最新 config
        if (
            self._app_controller is not None
            and self._settings_panel is not None
        ):
            try:
                self._settings_panel.load_config(self._app_controller.config)
                # 傳遞 HotwordManager 引用給熱詞分頁
                hotword_mgr = getattr(self._app_controller, "_hotword", None)
                self._settings_panel._tab_hotword.set_manager(hotword_mgr)
            except Exception as err:
                logger.error("刷新設定面板失敗: %s", err)

        self._stack.setCurrentIndex(_PAGE_SETTINGS)
        logger.debug("切換到設定頁")

    def _navigate_to_voice(self) -> None:
        """切換回語音頁（不儲存）。"""
        self._stack.setCurrentIndex(_PAGE_VOICE)
        logger.debug("切換到語音頁")

    def _ask_unsaved_settings(self) -> str:
        """問用戶未儲存的設定要怎麼處理，回傳 save / discard / cancel。"""
        return ask_unsaved(self, "設定有未儲存的變更。", "離開會回復成上次儲存的內容。", "儲存並離開")

    @Slot()
    def _on_settings_back(self) -> None:
        """設定頁「返回（不儲存）」：有未儲存變更時先問（U10）。"""
        panel = self._settings_panel
        if panel is None or not panel.is_dirty():
            self._navigate_to_voice()
            return

        choice = self._ask_unsaved_settings()
        if choice == "save":
            self._on_settings_save()
        elif choice == "discard":
            logger.info("使用者放棄未儲存的設定變更")
            self._navigate_to_voice()
        # cancel：留在設定頁，什麼都不做

    @Slot()
    def _on_settings_save(self) -> None:
        """設定頁「儲存」按鈕：讀取 config，發出信號，返回語音頁。"""
        if self._settings_panel is None:
            return
        try:
            new_config = self._settings_panel.get_config()
            # 設定頁的 ui 座標是「開啟設定頁那一刻」的快照，可能已被拖動 /
            # 「重置到底部中央」改過 → 以 live config 校正，避免靜默覆蓋
            if self._app_controller is not None:
                new_config = merge_live_indicator_position(
                    new_config, self._app_controller.config,
                )
            logger.info("設定已儲存，發出 settings_save_requested")
            self.settings_save_requested.emit(new_config)
            self._navigate_to_voice()
        except Exception as err:
            logger.error("儲存設定失敗: %s", err, exc_info=True)
            self._tray.show_message("CC語音", f"儲存失敗：{err}")

    def _on_mic_test(self) -> None:
        """從設定頁觸發麥克風測試。"""
        if self._app_controller is not None:
            self._app_controller._show_mic_test()

    # ─── 視窗設定 ──────────────────────────────────────────

    def _setup_window(self) -> None:
        """設定視窗基本屬性：標題、大小、圖標、居中。"""
        self.setWindowTitle("CC語音")
        self.setMinimumSize(780, 560)
        saved = self._window_settings.value("mainWindow/size", QSize(840, 780))
        size = saved if isinstance(saved, QSize) and saved.isValid() else QSize(840, 780)
        from PySide6.QtWidgets import QApplication
        screen = QApplication.primaryScreen()
        if screen is not None:
            size = size.boundedTo(screen.availableGeometry().size())
        self.resize(size)

        self._window_icon = self._load_window_icon()
        self.setWindowIcon(self._window_icon)

        self._center_on_screen()

    def _setup_ui(self) -> None:
        """建構完整的 UI 佈局（QStackedWidget 雙頁）。"""
        central = QWidget()
        self.setCentralWidget(central)

        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        self._stack = QStackedWidget()
        root_layout.addWidget(self._stack)

        # 頁面 0：語音頁
        self._stack.addWidget(self._build_voice_page())

        # 頁面 1：設定頁
        self._settings_panel = None  # 在 _build_settings_page 中賦值
        self._stack.addWidget(self._build_settings_page())

        # 頁面 2：文件轉錄頁
        self._tab_transcribe = None  # 在 _build_transcribe_page 中賦值
        self._stack.addWidget(self._build_transcribe_page())

        self._stack.setCurrentIndex(_PAGE_VOICE)

    def _setup_tray(self) -> None:
        """建立系統托盤圖標。"""
        self._tray = VoiceTrayIcon(parent=self)
        self._tray.show()
        logger.info("系統托盤已啟動")

    # ─── 頁面建構 ──────────────────────────────────────────

    def _build_voice_page(self) -> QWidget:
        """
        建構語音頁（原有 UI 封裝 + 右上角齒輪按鈕）。

        Returns:
            語音頁 QWidget
        """
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(12, 8, 12, 8)
        layout.setSpacing(6)

        # ── 頂部列：狀態（左）+ 齒輪按鈕（右）────
        top_bar = QHBoxLayout()
        top_bar.setContentsMargins(0, 0, 0, 0)
        top_bar.setSpacing(4)

        # 狀態容器
        status_container = QWidget()
        status_container.setStyleSheet(
            "background-color: #f0f0f0;"
            "color: #333333;"
            "border: 1px solid #d0d0d0;"
            "border-radius: 4px;"
        )
        status_inner = QHBoxLayout(status_container)
        status_inner.setContentsMargins(8, 4, 8, 4)

        dot = QLabel("\u25CF")  # ●
        dot.setStyleSheet("color: #4CAF50; font-size: 14px; border: none;")
        dot.setFixedWidth(20)
        self._status_dot = dot

        label = QLabel(f"  {STATUS_READY}", styleSheet='font-size: 13px; border: none; color: #333333;')
        font = QFont("Microsoft YaHei", 10)
        label.setFont(font)
        self._status_label = label

        status_inner.addWidget(dot)
        status_inner.addWidget(label)
        status_inner.addStretch()

        # 文件轉錄按鈕
        _btn_style = (
            "QToolButton {"
            "  border: 1px solid #d0d0d0;"
            "  border-radius: 4px;"
            "  font-size: 14px;"
            "  color: #666666;"
            "  background-color: #f0f0f0;"
            "}"
            "QToolButton:hover {"
            "  background-color: #e0e0e0;"
            "  color: #333333;"
            "}"
        )
        top_bar.addWidget(status_container, stretch=1)
        for symbol, hint, action in (
            ("📄", "文件轉錄", self._navigate_to_transcribe), ("⚙", "設置", self._navigate_to_settings),
        ):
            button = QToolButton(text=symbol, toolTip=hint, styleSheet=_btn_style)
            button.setFixedSize(30, 30)
            button.clicked.connect(action)
            top_bar.addWidget(button)
        layout.addLayout(top_bar)

        # ── 中央文字區域 ──────────────────────────
        self._text_area = self._create_text_area()
        layout.addWidget(self._text_area, stretch=1)

        # ── 轉錄進度條（預設隱藏）────────────────
        self._progress_bar = self._create_progress_bar()
        layout.addWidget(self._progress_bar)

        # ── 底部版本標籤 ──────────────────────────
        self._version_label = QLabel(f"v{self._version}", alignment=Qt.AlignmentFlag.AlignRight)
        self._version_label.setStyleSheet("color: #999999; font-size: 11px;")
        ver_font = QFont("Microsoft YaHei", 8)
        self._version_label.setFont(ver_font)
        layout.addWidget(self._version_label)

        return page

    def _build_settings_page(self) -> QWidget:
        """
        建構設定頁（SettingsPanel + 頂部返回按鈕 + 底部儲存按鈕）。

        Returns:
            設定頁 QWidget
        """
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(8, 6, 8, 8)
        layout.setSpacing(4)

        # ── 頂部列：返回按鈕 + 標題 ──────────────
        top_bar = QHBoxLayout()

        # 文案講清楚它不會儲存：舊的「← 返回」看起來像瀏覽器返回，
        # 很多人以為等同「完成」，按下去五分鐘的設定就沒了（U10）
        back_btn = QPushButton("← 返回（不儲存）")
        back_btn.setFixedWidth(130)
        back_btn.setStyleSheet(
            "QPushButton {"
            "  font-size: 13px;"
            "  color: #1565C0;"
            "  border: 1px solid #90CAF9;"
            "  border-radius: 4px;"
            "  padding: 4px 8px;"
            "  background-color: #E3F2FD;"
            "}"
            "QPushButton:hover { background-color: #BBDEFB; color: #0D47A1; }"
            "QPushButton:pressed { background-color: #90CAF9; }"
            "QPushButton:focus { outline: none; background-color: #BBDEFB; }"
        )
        back_btn.clicked.connect(self._on_settings_back)

        settings_title = QLabel("設置", styleSheet='font-size: 14px; font-weight: bold; color: #333333;')
        title_font = QFont("Microsoft YaHei", 11)
        settings_title.setFont(title_font)

        top_bar.addWidget(back_btn)
        top_bar.addSpacing(8)
        top_bar.addWidget(settings_title)
        top_bar.addStretch()
        layout.addLayout(top_bar)

        # ── SettingsPanel ─────────────────────────
        if self._app_controller is not None:
            try:
                from gui.settings_panel import SettingsPanel
                self._settings_panel = SettingsPanel(
                    self._app_controller.config,
                    parent=page,
                    recording_db=getattr(self._app_controller, '_recording_db', None),
                )
                layout.addWidget(self._settings_panel, stretch=1)
                # 轉發錄音歷史重新處理信號
                self._settings_panel._tab_history.reprocess_requested.connect(
                    self.reprocess_requested
                )
                # 轉發麥克風測試信號
                self._settings_panel.mic_test_requested.connect(self._on_mic_test)
                # 轉發浮窗歸位請求（即時生效，不等「儲存」）
                self._settings_panel.indicator_reset_requested.connect(
                    self._on_indicator_reset_requested
                )
                self._settings_panel.setStyleSheet(_SETTINGS_STYLESHEET)
            except Exception as err:
                logger.error("無法建立 SettingsPanel: %s", err, exc_info=True)
                placeholder = QLabel(f"設置面板初始化失敗：{err}", wordWrap=True)
                layout.addWidget(placeholder, stretch=1)
        else:
            # 獨立測試模式（無 controller）
            placeholder = QLabel("設置不可用（無 app_controller）")
            placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
            layout.addWidget(placeholder, stretch=1)

        # ── 底部列：儲存按鈕 ──────────────────────
        bottom_bar = QHBoxLayout()
        bottom_bar.addStretch()

        save_btn = QPushButton("儲存")
        save_btn.setFixedWidth(80)
        save_btn.setStyleSheet(
            "QPushButton {"
            "  background-color: #4CAF50;"
            "  color: white;"
            "  border: none;"
            "  border-radius: 4px;"
            "  padding: 5px 16px;"
            "  font-size: 13px;"
            "}"
            "QPushButton:hover { background-color: #43A047; }"
            "QPushButton:pressed { background-color: #388E3C; }"
        )
        save_btn.clicked.connect(self._on_settings_save)
        bottom_bar.addWidget(save_btn)
        layout.addLayout(bottom_bar)

        return page

    def _build_transcribe_page(self) -> QWidget:
        """建構文件轉錄頁（TranscribeTab + 頂部返回按鈕）。"""
        from gui.widgets.transcribe_tab import TranscribeTab

        page = QWidget(styleSheet=_SETTINGS_STYLESHEET)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(8, 6, 8, 8)
        layout.setSpacing(4)

        # ── 頂部列：返回按鈕 + 標題 ──────────────
        top_bar = QHBoxLayout()

        back_btn = QPushButton("← 返回")
        back_btn.setFixedWidth(80)
        back_btn.setStyleSheet(
            "QPushButton {"
            "  font-size: 13px;"
            "  color: #1565C0;"
            "  border: 1px solid #90CAF9;"
            "  border-radius: 4px;"
            "  padding: 4px 8px;"
            "  background-color: #E3F2FD;"
            "}"
            "QPushButton:hover { background-color: #BBDEFB; color: #0D47A1; }"
            "QPushButton:pressed { background-color: #90CAF9; }"
            "QPushButton:focus { outline: none; background-color: #BBDEFB; }"
        )
        back_btn.clicked.connect(self._navigate_to_voice)

        title = QLabel("文件轉錄", styleSheet='font-size: 14px; font-weight: bold; color: #333333;')
        title.setFont(QFont("Microsoft YaHei", 11))

        top_bar.addWidget(back_btn)
        top_bar.addSpacing(8)
        top_bar.addWidget(title)
        top_bar.addStretch()
        layout.addLayout(top_bar)

        # ── TranscribeTab 主體 ────────────────────
        file_cfg = self._app_controller.config.file if self._app_controller is not None else None
        from utils.config import FileConfig
        self._tab_transcribe = TranscribeTab(file_cfg or FileConfig(), parent=page)
        layout.addWidget(self._tab_transcribe, stretch=1)

        return page

    def _navigate_to_transcribe(self) -> None:
        """切換到文件轉錄頁。錄音/識別/LLM 進行中時拒絕。"""
        if self._current_status in _BUSY_STATUSES:
            self._tray.show_message("CC語音", "請等待目前操作完成再開啟文件轉錄")
            logger.warning("狀態 %s 下拒絕開啟轉錄頁", self._current_status)
            return
        self._stack.setCurrentIndex(_PAGE_TRANSCRIBE)
        logger.debug("切換到文件轉錄頁")

    # ─── UI 元件建構 ───────────────────────────────────────

    def _create_text_area(self) -> QTextEdit:
        """建構中央識別結果文字區域（唯讀）。"""
        text_area = QTextEdit(readOnly=True, placeholderText='識別結果將顯示在這裡...')

        font = QFont("Microsoft YaHei", 10)
        text_area.setFont(font)
        text_area.setStyleSheet(
            "QTextEdit {"
            "  border: 1px solid #d0d0d0;"
            "  border-radius: 4px;"
            "  padding: 8px;"
            "  background-color: #fafafa;"
            "  color: #333333;"
            "}"
        )
        return text_area

    def _create_progress_bar(self) -> QProgressBar:
        """建構底部轉錄進度條（預設隱藏）。"""
        bar = QProgressBar()
        bar.setRange(0, 100)
        bar.setValue(0)
        bar.setTextVisible(True)
        bar.setFormat("%p% — 準備中")
        bar.setFixedHeight(22)
        bar.setStyleSheet(
            "QProgressBar {"
            "  border: 1px solid #d0d0d0;"
            "  border-radius: 4px;"
            "  text-align: center;"
            "  background-color: #f5f5f5;"
            "  color: #333333;"
            "}"
            "QProgressBar::chunk {"
            "  background-color: #4CAF50;"
            "  border-radius: 3px;"
            "}"
        )
        bar.hide()
        return bar

    # ─── 轉錄進度 ─────────────────────────────────────────

    @Slot(float, str)
    def update_transcribe_progress(self, ratio: float, message: str) -> None:
        """
        更新轉錄進度條。

        進度條的顯示 / 隱藏改由 `show_progress()` 與
        `on_transcribe_batch_finished()` 集中管理，避免多檔時
        前一檔 100% 觸發的 hide 把後續檔案的進度條藏掉。

        Args:
            ratio: 0.0 ~ 1.0 進度比例
            message: 進度訊息
        """
        percent = int(ratio * 100)
        self._progress_bar.setValue(percent)
        self._progress_bar.setFormat(f"%p% — {message}")
        if ratio <= 0:
            self._progress_bar.show()

    @Slot(str, str)
    def update_file_status(self, file_path: str, status: str) -> None:
        """轉發文件狀態更新到轉錄頁籤。"""
        if self._tab_transcribe is not None:
            self._tab_transcribe.update_file_status(file_path, status)

    @Slot()
    def show_progress(self) -> None:
        """顯示轉錄進度條，並取消任何待執行的隱藏定時器。"""
        if self._progress_hide_timer is not None:
            self._progress_hide_timer.stop()
            self._progress_hide_timer = None
        self._progress_bar.setValue(0)
        self._progress_bar.setFormat("%p% — 準備中")
        self._progress_bar.show()
        self.showNormal()
        self.activateWindow()

    def hide_progress(self) -> None:
        """隱藏轉錄進度條。"""
        if self._progress_hide_timer is not None:
            self._progress_hide_timer.stop()
            self._progress_hide_timer = None
        self._progress_bar.hide()

    @Slot()
    def on_transcribe_batch_finished(self) -> None:
        """整批轉錄結束：解除 TranscribeTab 忙碌狀態，延遲 3s 收起進度條。"""
        if self._tab_transcribe is not None:
            self._tab_transcribe.set_busy(False)
        if self._progress_hide_timer is not None:
            self._progress_hide_timer.stop()
        self._progress_hide_timer = QTimer(self, singleShot=True, timeout=self._progress_bar.hide)
        self._progress_hide_timer.start(3000)

    # ─── 文件選擇 ──────────────────────────────────────────

    def open_file_dialog(self) -> None:
        """開啟文件選擇對話框（供托盤選單調用）。"""
        from transcribe.file_transcriber import MEDIA_EXTENSIONS

        ext_list = " ".join(f"*{ext}" for ext in sorted(MEDIA_EXTENSIONS))
        filter_str = f"Media Files ({ext_list});;All Files (*)"

        files, _ = QFileDialog.getOpenFileNames(
            self, "選擇音視頻文件", "", filter_str,
        )
        if files:
            paths = [Path(f) for f in files]
            logger.info("使用者選擇了 %d 個文件", len(paths))
            self.files_dropped.emit(paths, None)

    # ─── 拖放事件 ──────────────────────────────────────────

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        """拖入事件：檢查是否包含支援的媒體文件。"""
        from transcribe.file_transcriber import MEDIA_EXTENSIONS

        mime_data = event.mimeData()
        if mime_data.hasUrls():
            for url in mime_data.urls():
                if url.isLocalFile():
                    suffix = Path(url.toLocalFile()).suffix.lower()
                    if suffix in MEDIA_EXTENSIONS:
                        event.acceptProposedAction()
                        return

        event.ignore()

    def dropEvent(self, event: QDropEvent) -> None:
        """放下事件：收集媒體文件並發射 files_dropped 信號。"""
        from transcribe.file_transcriber import MEDIA_EXTENSIONS

        paths = []
        for url in event.mimeData().urls():
            if url.isLocalFile():
                path = Path(url.toLocalFile())
                if path.suffix.lower() in MEDIA_EXTENSIONS:
                    paths.append(path)

        if paths:
            logger.info("拖放接收 %d 個媒體文件", len(paths))
            event.acceptProposedAction()
            self.files_dropped.emit(paths, None)
        else:
            event.ignore()

    # ─── 托盤信號連接 ─────────────────────────────────────

    def _connect_tray_signals(self) -> None:
        """將托盤圖標的信號連接到對應的槽。

        僅連接純 UI 信號（顯示視窗、退出、設置頁切換）。
        業務邏輯信號（複製、熱詞、糾錯、清除記憶等）由 VoiceApp._init_gui() 連接。
        """
        self._tray.show_window_requested.connect(self._on_show_window)
        self._tray.quit_requested.connect(self._on_quit_requested)
        self._tray.settings_requested.connect(self._on_settings)

    # ─── 托盤信號槽 ───────────────────────────────────────

    @Slot()
    def _on_show_window(self) -> None:
        """托盤雙擊：顯示並激活主視窗。"""
        self.showNormal()
        self.activateWindow()
        self.raise_()
        logger.debug("主視窗已顯示")

    @Slot()
    def _on_quit_requested(self) -> None:
        """托盤退出：強制關閉視窗，通知 controller。"""
        logger.info("使用者請求退出")

        if self._app_controller is not None:
            self._app_controller.shutdown()

        self.force_close()

    @Slot()
    def _on_settings(self) -> None:
        """托盤「設置」→ 顯示視窗並切換到設定頁。"""
        logger.info("托盤設置請求")
        self.showNormal()
        self.activateWindow()
        self.raise_()
        self._navigate_to_settings()

    # ─── 事件覆寫 ──────────────────────────────────────────

    def changeEvent(self, event: object) -> None:
        """視窗狀態變更事件。最小化時隱藏到托盤。"""
        super().changeEvent(event)  # type: ignore[arg-type]

        if self.isMinimized():
            self.hide()
            self._tray.show_message("CC語音", "已最小化到系統托盤")
            logger.debug("視窗最小化到托盤")

    def closeEvent(self, event: QCloseEvent) -> None:
        """視窗關閉事件。非強制退出時隱藏到托盤而非真正關閉。"""
        self._save_window_size()
        if self._force_quit:
            logger.info("視窗正在關閉（強制退出）")
            self._tray.hide()
            event.accept()
            return

        event.ignore()
        self.hide()
        self._tray.show_message("CC語音", "已隱藏到系統托盤，雙擊圖標顯示")
        logger.debug("視窗隱藏到托盤（關閉按鈕）")

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        if self.isVisible() and not self.isMinimized():
            self._save_size_timer.start()

    def _save_window_size(self) -> None:
        self._save_size_timer.stop()
        size = self.normalGeometry().size() if self.isMinimized() else self.size()
        if size.isValid():
            self._window_settings.setValue("mainWindow/size", size)
            self._window_settings.sync()

    # ─── 內部工具 ──────────────────────────────────────────

    def _trim_results(self) -> None:
        """裁剪文字區域，只保留最近 _MAX_RESULT_LINES 行。"""
        text = self._text_area.toPlainText()
        lines = text.split("\n")

        if len(lines) > _MAX_RESULT_LINES:
            trimmed = "\n".join(lines[-_MAX_RESULT_LINES:])
            self._text_area.setPlainText(trimmed)

            cursor = self._text_area.textCursor()
            cursor.movePosition(cursor.MoveOperation.End)
            self._text_area.setTextCursor(cursor)

    def _center_on_screen(self) -> None:
        """將視窗居中放置在主螢幕上。"""
        from PySide6.QtWidgets import QApplication

        screen = QApplication.primaryScreen()
        if screen is not None:
            geometry = screen.availableGeometry()
            x = (geometry.width() - self.width()) // 2 + geometry.x()
            y = (geometry.height() - self.height()) // 2 + geometry.y()
            self.move(x, y)

    @staticmethod
    def _load_window_icon() -> QIcon:
        """載入視窗圖標，失敗時返回空圖標。"""
        if _ICON_PATH.exists():
            icon = QIcon(str(_ICON_PATH))
            if not icon.isNull():
                return icon
        return QIcon()
