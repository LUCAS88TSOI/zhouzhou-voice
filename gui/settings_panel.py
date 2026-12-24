"""
州州語音 - 設定面板（可嵌入 Widget）

SettingsPanel 是 SettingsDialog 的無框版本，可直接嵌入到任何父 Widget。
不依賴 QDialog，不含 OK/Cancel 按鈕列。
由外層容器（如 MainWindow 的設定頁）負責「儲存」和「返回」邏輯。

用法：
    panel = SettingsPanel(config=current_config, parent=parent_widget)
    panel.load_config(updated_config)   # 每次顯示前刷新
    new_config = panel.get_config()     # 讀取 UI 值
"""

from __future__ import annotations

import threading
import time
from dataclasses import replace
from typing import Any, Dict

from PySide6.QtCore import Q_ARG, QMetaObject, Qt, QTimer, Signal, Slot
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLayout,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTabWidget,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from core.recording_db import RecordingDatabase
from core.model_catalog import get_model_info
from gui.widgets.asr_tab import ASRModelTab
from gui.widgets.history_tab import HistoryTab
from gui.widgets.hotword_tab import HotwordTab
from gui.widgets.llm_benchmark_dialog import LlmBenchmarkDialog
from gui.widgets.provider_combo import ProviderCombo, visible_provider_entries
from gui.widgets.role_tab import RoleTab
from gui.widgets.shortcut_input import ShortcutInput
from gui.widgets.wheel_guard import install_wheel_guard
from utils.config import (
    AppConfig,
    HistoryConfig,
    HotwordConfig,
    LLMConfig,
    OPENROUTER_ASR_DEFAULT_MODEL,
    OutputConfig,
    QwenASRConfig,
    ServerConfig,
    ShortcutConfig,
)
from utils.logger import get_logger

logger = get_logger("settings_panel")

# 專案與贊助連結（單一來源，README 與測試共用此處定義的值）
PROJECT_URL = "https://github.com/LUCAS88TSOI/zhouzhou-voice"
DONATE_URL = "https://zhouzhou-voice.vercel.app/#donate"
PAYME_URL = "https://payme.hsbc/289b982f31514bdfafa7d3e597aa1ab2"

# 浮窗重置按鈕的常態文字與「已生效」回饋（回饋顯示時長，毫秒）
_RESET_INDICATOR_TEXT = "重置浮窗到底部中央"
_RESET_INDICATOR_DONE_TEXT = "✓ 已重置，下次錄音顯示在螢幕底部中央"
_RESET_FEEDBACK_MS = 2500


class SettingsPanel(QWidget):
    """
    可嵌入的設定面板（QWidget）。

    包含六個頁籤：快捷鍵、語音識別、LLM、角色、輸出、關於。
    所有配置修改遵循不可變原則：透過 dataclasses.replace() 建立新物件。
    """

    mic_test_requested = Signal()  # 請求開啟麥克風測試
    # 請求把桌面浮窗歸位到底部中央。座標由 VoiceApp 擁有（拖動即時寫入），
    # 故此按鈕不走「儲存」流程，直接即時生效 + 即時存檔。
    indicator_reset_requested = Signal()
    # 背景抓取模型清單完成：(provider_key, models, error_msg)
    _models_fetched = Signal(str, list, str)

    def __init__(
        self,
        config: AppConfig,
        parent: QWidget | None = None,
        recording_db: RecordingDatabase | None = None,
    ) -> None:
        super().__init__(parent)
        self._config = config

        # 服務商欄位暫存快取 & 當前編輯中的 provider key
        self._provider_cache_store: Dict[str, Dict[str, str]] = {}
        self._current_provider_key: str = ""
        # 各 provider 的置頂模型（編輯中暫存，儲存時寫回 config）
        self._pinned_store: Dict[str, list[str]] = {}
        # 各 provider 的批量測速選取模型（編輯中暫存，儲存時寫回 config）
        self._benchmark_store: Dict[str, list[str]] = {}
        # 正在背景抓取模型清單的 provider（防重複觸發）
        self._fetching_models: set[str] = set()
        self._models_fetched.connect(self._on_models_fetched)

        # ── 主佈局 ────────────────────────────────
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self._tabs = QTabWidget()
        layout.addWidget(self._tabs)

        # 模型目錄（統一路徑解析）
        from utils.paths import MODELS_DIR
        self._models_dir = MODELS_DIR

        # 錄音歷史資料庫（優先使用外部傳入的實例）
        self._recording_db = recording_db or RecordingDatabase()

        # 建立六個頁籤
        self._tab_shortcut = self._build_shortcut_tab()
        self._tab_asr = self._build_asr_tab(config)
        self._tab_llm = self._build_llm_tab()
        self._tab_role = RoleTab(
            active_role_id=config.llm.active_role,
            custom_roles=config.llm.custom_roles,
            builtin_overrides=config.llm.builtin_overrides,
            parent=self,
        )
        self._tab_hotword = HotwordTab(
            config=config.hotword,
            parent=self,
        )
        self._tab_output = self._build_output_tab()
        self._tab_history = HistoryTab(self._recording_db, parent=self)
        self._tab_about = self._build_about_tab()

        self._tabs.addTab(self._tab_shortcut, "快捷鍵")
        self._tabs.addTab(self._tab_asr, "語音識別")
        self._tabs.addTab(self._tab_llm, "LLM")
        self._tabs.addTab(self._tab_role, "角色")
        self._tabs.addTab(self._tab_hotword, "熱詞")
        self._tabs.addTab(self._tab_output, "輸出")
        self._tabs.addTab(self._tab_history, "錄音歷史")
        self._tabs.addTab(self._tab_about, "關於")

        # ── 填入當前配置 ──────────────────────────
        self._load_from_config(config)
        self._snapshot_baseline()

        # 滾輪誤觸防護：要先撳一下先可以用滾輪改值（見 gui/widgets/wheel_guard.py）。
        # 必須喺所有頁籤建完之後先裝 —— 遞迴掃描只覆蓋當下存在嘅控件。
        install_wheel_guard(self)

        logger.debug("SettingsPanel 已建立")

    # ─────────────────────────────────────────────
    #  未儲存變更偵測（U10）
    #
    #  「← 返回」看起來就像瀏覽器返回，很多人以為等同「完成」。舊行為是
    #  直接切頁，下次進來 load_config() 把 UI 全部刷回舊值 —— 花五分鐘貼
    #  API Key、調參數，全部靜默歸零。
    # ─────────────────────────────────────────────

    def _snapshot_baseline(self) -> None:
        """記下當前 UI 值，作為「有沒有改過」的比對基準。

        必須深拷貝：RoleTab 是就地改寫同一批 dict 的，共用參考會讓比對
        永遠相等，髒檢查等於沒做。
        """
        import copy

        try:
            self._baseline = copy.deepcopy(self.get_config())
        except Exception as err:  # noqa: BLE001
            logger.warning("建立設定基準失敗: %s", err)
            self._baseline = None

    def is_dirty(self) -> bool:
        """UI 上是否有未儲存的變更。"""
        baseline = getattr(self, "_baseline", None)
        if baseline is None:
            return False
        try:
            return self.get_config() != baseline
        except Exception as err:  # noqa: BLE001 — 偵測壞掉不可以困住用戶
            logger.warning("比對設定變更失敗: %s", err)
            return False

    # ─────────────────────────────────────────────
    #  公開 API
    # ─────────────────────────────────────────────

    def refresh_history(self) -> None:
        """標記錄音歷史待刷新；分頁沒顯示時不會真的重建表格。"""
        self._tab_history.mark_dirty()

    def show_asr_tab(self) -> None:
        self._tabs.setCurrentWidget(self._tab_asr)

    def load_config(self, config: AppConfig) -> None:
        """
        用新的 AppConfig 刷新所有 UI 控件。

        每次顯示設定頁面前應呼叫，確保顯示最新的配置值。
        同時清空服務商快取，避免顯示上次未儲存的殘留值。
        注意：角色頁籤（RoleTab）和 ASR 頁籤維護自身狀態，不在此重置。

        Args:
            config: 最新的 AppConfig 快照
        """
        self._config = config
        # 清空暫存快取，確保顯示最新 config 而非未儲存的舊值
        self._provider_cache_store.clear()
        self._current_provider_key = ""

        self._load_from_config(config)
        self._snapshot_baseline()
        logger.debug("SettingsPanel 已刷新配置")

    def get_config(self) -> AppConfig:
        """
        從當前 UI 值建立新的 AppConfig（不可變）。

        Returns:
            全新的 AppConfig 實例
        """
        providers = self._build_updated_providers()

        new_shortcut = ShortcutConfig(
            key=self._key_input.get_key(),
            threshold=round(self._threshold_spin.value(), 1),
            suppress=self._suppress_check.isChecked(),
            repolish_key=self._repolish_key_input.get_key(),
            repolish_instant=self._repolish_instant_combo.currentIndex() == 0,
            polish_selection_key=self._polish_selection_key_input.get_key(),
            polish_selection_instant=self._polish_selection_instant_combo.currentIndex() == 0,
        )

        new_llm = LLMConfig(
            enabled=self._llm_enabled_check.isChecked(),
            active_provider=self._provider_combo.get_provider_key(),
            active_role=self._tab_role.get_active_role_id(),
            stop_key=self._stop_key_combo.get_key(),
            **self._generation_values(),
            output_token_cap=self._output_token_cap.value(),
            providers=providers,
            custom_roles=self._tab_role.get_custom_roles(),
            builtin_overrides=self._tab_role.get_builtin_overrides(),
            repolish_provider=self._repolish_provider_combo.currentData() or "",
            repolish_model=self._repolish_model_input.currentText().strip() if self._repolish_provider_combo.currentData() else "",
            repolish_role=self._tab_role.get_repolish_role(),
            **{"repolish_" + k: v for k, v in self._generation_values("repolish_").items()},
            polish_timeout=float(self._polish_timeout_spin.value()),
            min_polish_chars=self._min_polish_chars_spin.value(),
            allow_provider_failover=self._failover_cb.isChecked(),
        )

        new_output = OutputConfig(
            paste_mode=self._paste_mode_check.isChecked(),
            restore_clip=self._restore_clip_check.isChecked(),
            restore_clip_delay=self._restore_clip_delay.value(),
            traditional_convert=self._trad_convert_check.isChecked(),
            traditional_locale=self._locale_combo.currentText(),
            format_num=self._format_num_check.isChecked(),
            format_spell=self._format_spell_check.isChecked(),
            trash_punc=self._trash_punc_input.text(),
            punc_strip_mode=(
                self._punc_scope_combo.currentData()
                if self._punc_strip_check.isChecked()
                else "off"
            ),
        )

        new_asr = replace(
            self._config.asr,
            model=self._tab_asr_inner.get_selected_model_key(),
            provider=self._asr_provider.currentData(),
            openrouter=replace(
                self._config.asr.openrouter,
                model=self._openrouter_asr_model.currentText(),
                api_key=self._openrouter_asr_key.text(),
            ),
            qwen=QwenASRConfig(
                cpu_threads=self._qwen_threads.value(),
                segment_seconds=self._qwen_segment.value(),
                max_new_tokens=self._qwen_new_tokens.value(),
                max_total_len=self._qwen_total_tokens.value(),
                temperature=self._qwen_temperature.value(),
                top_p=self._qwen_top_p.value(),
                use_input_context=self._qwen_input_context.isChecked(),
            ),
        )

        new_audio = replace(
            self._config.audio,
            max_recording_seconds=self._max_recording_spin.value(),
        )

        history_values = self._tab_history.get_config_values()
        new_history = HistoryConfig(
            enabled=history_values["enabled"],
            min_duration=history_values["min_duration"],
            max_records=self._config.history.max_records,
            auto_cleanup_days=self._config.history.auto_cleanup_days,
        )

        new_hotword = self._tab_hotword.get_hotword_config()

        # 只帶 show_indicator；indicator_x/y 與 auto_center 由 VoiceApp 擁有，
        # 由 MainWindow._on_settings_save 呼叫 utils.config.merge_live_indicator_position()
        # 以 live 值覆蓋，避免此處的過期快照 clobber 掉拖動 / 重置結果
        new_ui = replace(
            self._config.ui,
            show_indicator=self._show_indicator_check.isChecked(),
        )

        return replace(
            self._config,
            shortcut=new_shortcut,
            asr=new_asr,
            llm=new_llm,
            output=new_output,
            history=new_history,
            hotword=new_hotword,
            file=self._config.file,
            ui=new_ui,
            audio=new_audio,
            server=ServerConfig(
                enabled=self._server_enabled_check.isChecked(),
                port=self._server_port_spin.value(),
                lite=self._server_lite_check.isChecked(),
            ),
        )

    # ─────────────────────────────────────────────
    #  頁籤 1：快捷鍵
    # ─────────────────────────────────────────────

    def _build_shortcut_tab(self) -> QWidget:
        """建構快捷鍵設定頁籤（包裹在 QScrollArea 確保所有欄位可見）。"""
        inner = QWidget()
        form = QFormLayout(inner)
        form.setContentsMargins(8, 8, 8, 8)

        self._key_input = ShortcutInput()
        form.addRow("觸發按鍵：", self._key_input)

        self._threshold_spin = QDoubleSpinBox(minimum=0.1, maximum=1.0, singleStep=0.1, decimals=1, suffix=" 秒")
        form.addRow("長按門檻：", self._threshold_spin)

        self._suppress_check = QCheckBox("攔截原按鍵（停用後 CapsLock 可即時切換大小寫）")
        form.addRow(self._suppress_check)

        self._repolish_key_input = ShortcutInput()
        form.addRow("重新潤色鍵：", self._repolish_key_input)

        self._repolish_instant_combo = QComboBox()
        self._repolish_instant_combo.addItems(["速發（鬆開觸發）", "長按（按住 0.3 秒）"])
        form.addRow("重新潤色模式：", self._repolish_instant_combo)

        self._polish_selection_key_input = ShortcutInput()
        form.addRow("潤色選取文字鍵：", self._polish_selection_key_input)

        self._polish_selection_instant_combo = QComboBox()
        self._polish_selection_instant_combo.addItems(["速發（鬆開觸發）", "長按（按住 0.3 秒）"])
        form.addRow("潤色選取文字模式：", self._polish_selection_instant_combo)

        return self._scrollable_settings(inner)

    @staticmethod
    def _scrollable_settings(content: QWidget) -> QScrollArea:
        content.layout().setSizeConstraint(QLayout.SizeConstraint.SetMinimumSize)
        scroll = QScrollArea(frameShape=QScrollArea.Shape.NoFrame, widgetResizable=True)
        scroll.setWidget(content)
        return scroll

    # ─────────────────────────────────────────────
    #  頁籤 2：語音識別
    # ─────────────────────────────────────────────

    def _build_asr_tab(self, config: AppConfig) -> QWidget:
        """建構語音供應商、模型同錄音設定。"""
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)

        self._tab_asr_inner = ASRModelTab(
            models_dir=self._models_dir,
            current_key=config.asr.model,
            parent=self,
        )
        self._tab_asr_inner.add_model_settings(self._build_qwen_settings())
        self._tab_asr_inner.model_changed.connect(self._show_qwen_settings)
        self._show_qwen_settings(self._tab_asr_inner.get_selected_model_key())
        layout.addWidget(self._tab_asr_inner)

        recording_group = QGroupBox("錄音設定")
        recording_form = QFormLayout(recording_group)
        self._max_recording_spin = QSpinBox()
        self._max_recording_spin.setRange(1, 999999)
        self._max_recording_spin.setSuffix(" 秒")
        self._max_recording_spin.setToolTip(
            "單次錄音最長秒數，達到上限自動停止錄音並通知。"
        )
        recording_form.addRow("錄音時長上限：", self._max_recording_spin)
        layout.addWidget(recording_group)

        server_group = QGroupBox("伺服器模式（俾 Spokenly 調用）")
        server_form = QFormLayout(server_group)
        self._server_enabled_check = QCheckBox("開放本機語音識別接口（儲存後自動重啟）")
        self._server_enabled_check.setToolTip(
            "喺 127.0.0.1 開一個 OpenAI 兼容接口，俾 Spokenly 等 App 調用本機模型。\n"
            "只係開接口時，CapsLock 錄音、LLM 潤色等所有功能照用。"
        )
        self._server_lite_check = QCheckBox("精簡模式：停用錄音、快捷鍵、LLM，只做接口（省資源）")
        self._server_lite_check.setToolTip(
            "剔咗：州州只負責俾 Spokenly 識別，唔會同 Spokenly 搶 CapsLock。\n"
            "唔剔：州州完整功能照用，同時開放接口。"
        )
        self._server_enabled_check.toggled.connect(self._server_lite_check.setEnabled)
        self._server_port_spin = QSpinBox()
        self._server_port_spin.setRange(1024, 65535)
        self._server_url_label = QLabel()
        self._server_url_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self._server_port_spin.valueChanged.connect(
            lambda port: self._server_url_label.setText(
                f"Spokenly → 新增供應商 → OpenAI Compatible\n"
                f"URL：http://127.0.0.1:{port}/v1　Key：隨便填"
            )
        )
        server_form.addRow(self._server_enabled_check)
        server_form.addRow(self._server_lite_check)
        server_form.addRow("Port：", self._server_port_spin)
        server_form.addRow(self._server_url_label)
        layout.insertWidget(0, server_group)
        layout.insertWidget(0, self._build_asr_provider_group())
        self._asr_provider.currentIndexChanged.connect(self._show_asr_provider_settings)
        self._server_enabled_check.toggled.connect(self._show_asr_provider_settings)

        return self._scrollable_settings(page)

    def _build_asr_provider_group(self) -> QGroupBox:
        group = QGroupBox("語音轉文字")
        layout = QVBoxLayout(group)
        provider_form = QFormLayout()
        layout.addLayout(provider_form)
        self._asr_provider = QComboBox()
        self._asr_provider.addItem("本機（離線）", "local")
        self._asr_provider.addItem("OpenRouter（雲端）", "openrouter")
        provider_form.addRow("語音供應商", self._asr_provider)

        self._openrouter_asr_settings = QWidget()
        form = QFormLayout(self._openrouter_asr_settings)
        form.setContentsMargins(0, 0, 0, 0)
        self._openrouter_asr_model = QComboBox(editable=True)
        self._openrouter_asr_model.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self._openrouter_asr_model.addItems([
            OPENROUTER_ASR_DEFAULT_MODEL,
            "qwen/qwen3-asr-flash-2026-02-10",
            "openai/whisper-large-v3-turbo",
            "openai/gpt-4o-transcribe",
        ])
        self._openrouter_asr_key = QLineEdit(echoMode=QLineEdit.EchoMode.Password)
        self._openrouter_asr_key.setPlaceholderText("亦可用 OPENROUTER_API_KEY 環境變數")
        form.addRow("雲端語音模型 ID", self._openrouter_asr_model)
        form.addRow("OpenRouter API Key", self._openrouter_asr_key)
        notice = QLabel(
            '快捷鍵錄音、麥克風測試及匯入音檔會上傳至 OpenRouter，並可能收費。'
            '<br><a href="https://openrouter.ai/collections/speech-to-text-models">查看轉錄模型</a>'
            '　<a href="https://openrouter.ai/keys">管理 API Key</a>'
        )
        notice.setWordWrap(True)
        notice.setOpenExternalLinks(True)
        form.addRow(notice)
        layout.addWidget(self._openrouter_asr_settings)
        return group

    def _show_asr_provider_settings(self) -> None:
        cloud = self._asr_provider.currentData() == "openrouter"
        self._openrouter_asr_settings.setVisible(cloud)
        self._tab_asr_inner.setVisible(not cloud or self._server_enabled_check.isChecked())

    def _build_qwen_settings(self) -> QGroupBox:
        self._qwen_group = QGroupBox("Qwen3-ASR 設定")
        form = QFormLayout(self._qwen_group)
        self._qwen_input_context = QCheckBox("用輸入框前文輔助識別", toolTip='預設關閉。開啟後，錄音期間會嘗試從游標附近擷取術語作本機識別提示。未完成讀取時會直接識別。')
        form.addRow(self._qwen_input_context)

        self._qwen_threads = QSpinBox(minimum=1, maximum=64)
        self._qwen_segment = QSpinBox(minimum=1, maximum=30, suffix=" 秒")
        self._qwen_new_tokens = QSpinBox(minimum=1, maximum=4096)
        form.addRow("CPU 執行緒：", self._qwen_threads)
        form.addRow("每段音訊上限：", self._qwen_segment)
        form.addRow("每段輸出 token 上限：", self._qwen_new_tokens)

        advanced = QWidget()
        advanced_form = QFormLayout(advanced)
        advanced_form.setContentsMargins(0, 0, 0, 0)
        self._qwen_total_tokens = QSpinBox(minimum=512, maximum=4096)
        self._qwen_total_tokens.setToolTip("前文、音訊同輸出共用嘅 token 上限。設得太低可能令轉錄截斷。")
        self._qwen_total_tokens.valueChanged.connect(self._qwen_new_tokens.setMaximum)
        self._qwen_temperature = QDoubleSpinBox(decimals=6, minimum=0, maximum=2, singleStep=0.05)
        self._qwen_top_p = QDoubleSpinBox(minimum=0.01, maximum=1, singleStep=0.05)
        advanced_form.addRow("總 token 預算：", self._qwen_total_tokens)
        advanced_form.addRow("Temperature：", self._qwen_temperature)
        advanced_form.addRow("Top P：", self._qwen_top_p)

        actions = QHBoxLayout()
        advanced_button = QPushButton("進階解碼參數", checkable=True, toggled=advanced.setVisible)
        reset_button = QPushButton("重設 Qwen3-ASR 設定", clicked=self._reset_qwen_settings)
        actions.addWidget(advanced_button)
        actions.addWidget(reset_button)
        actions.addStretch()
        form.addRow(actions)
        form.addRow(advanced)
        advanced.hide()
        return self._qwen_group

    @Slot(str)
    def _show_qwen_settings(self, key: str) -> None:
        info = get_model_info(key)
        self._qwen_group.setVisible(info is not None and info.engine_type == "qwen3_asr")

    @Slot()
    def _reset_qwen_settings(self) -> None:
        self._load_qwen_settings(QwenASRConfig())

    def _load_qwen_settings(self, settings: QwenASRConfig) -> None:
        self._qwen_threads.setValue(settings.cpu_threads)
        self._qwen_segment.setValue(settings.segment_seconds)
        self._qwen_total_tokens.setValue(settings.max_total_len)
        self._qwen_new_tokens.setMaximum(settings.max_total_len)
        self._qwen_new_tokens.setValue(settings.max_new_tokens)
        self._qwen_temperature.setValue(settings.temperature)
        self._qwen_top_p.setValue(settings.top_p)
        self._qwen_input_context.setChecked(settings.use_input_context)

    # ─────────────────────────────────────────────
    #  頁籤 3：LLM
    # ─────────────────────────────────────────────

    def _build_llm_tab(self) -> QWidget:
        """建構 LLM 設定頁籤。"""
        page = QWidget()
        layout = QVBoxLayout(page)

        self._llm_enabled_check = QCheckBox("啟用 LLM 潤色")
        layout.addWidget(self._llm_enabled_check)

        # ── 服務商群組 ────────────────────────────
        provider_group = QGroupBox("服務商")
        provider_form = QFormLayout(provider_group)

        self._provider_combo = ProviderCombo(self._config.llm.providers)
        provider_form.addRow("服務商：", self._provider_combo)

        self._api_url_input, self._api_key_input, self._toggle_key_btn = self._provider_inputs(provider_form)

        model_row = QHBoxLayout()
        self._model_input = QComboBox(editable=True)
        self._model_input.lineEdit().setPlaceholderText("模型名稱")
        model_row.addWidget(self._model_input, stretch=1)
        self._refresh_models_btn = QPushButton("🔄", toolTip="從供應商取得最新模型清單", clicked=self._on_refresh_models_clicked)
        self._pin_model_btn = QPushButton("📌", checkable=True, toolTip="置頂/取消置頂此模型", clicked=self._on_toggle_pin_model)
        self._del_model_btn = QPushButton("×", toolTip="刪除此模型歷史記錄", clicked=self._on_delete_model_history)
        for button in (self._refresh_models_btn, self._pin_model_btn, self._del_model_btn):
            button.setFixedWidth(28)
            model_row.addWidget(button)
        self._model_input.currentTextChanged.connect(self._sync_pin_button)
        provider_form.addRow("模型：", model_row)

        self._benchmark_btn = QPushButton("批量測速", clicked=self._on_benchmark_clicked)
        self._benchmark_btn.setFixedWidth(80)
        self._benchmark_btn.setToolTip("勾選多個模型，批量測試回應速度，按最快排序並可一鍵套用")
        self._reset_provider_btn = QPushButton("重置", clicked=self._on_reset_provider, toolTip="重置此供應商為預設值")
        self._reset_provider_btn.setFixedWidth(60)
        self._test_btn, self._test_result_label = self._test_actions(
            provider_form, self._on_test_connection, self._benchmark_btn, self._reset_provider_btn,
        )
        layout.addWidget(provider_group)

        # ── 參數群組 ──────────────────────────────
        param_group = QGroupBox("生成參數")
        param_form = QFormLayout(param_group)

        self._add_generation_fields(param_form)
        self._output_token_cap = QSpinBox()
        self._output_token_cap.setRange(0, 32768)
        self._output_token_cap.setSpecialValueText("自動（長稿可上調）")
        self._output_token_cap.setToolTip(
            "限制主模型、重新潤色和備援每次請求的輸出 tokens，優先於額外參數。"
            "上限太低可能截斷長稿。輸入及多次請求仍可能分別收費。"
        )
        param_form.addRow("每次輸出硬上限：", self._output_token_cap)

        # 停滯上限：連續咁耐冇輸出先算死（唔係總時長，見 llm/deadline.py）
        self._polish_timeout_spin = QSpinBox()
        self._polish_timeout_spin.setRange(3, 120)
        self._polish_timeout_spin.setSuffix(" 秒")
        self._polish_timeout_spin.setToolTip(
            "LLM 連續幾耐冇任何輸出就當佢死咗，停止潤色、直接貼未潤色原文。\n"
            "推理模型（DeepSeek-R1／V4 等）思考期一路有輸出，唔會被誤殺；\n"
            "整次潤色另有總上限（此值 × 6，最多 300 秒）。"
        )
        param_form.addRow("潤色停滯逾時：", self._polish_timeout_spin)

        self._min_polish_chars_spin = QSpinBox()
        self._min_polish_chars_spin.setRange(1, 999999)
        self._min_polish_chars_spin.setSuffix(" 字以上才潤飾")
        self._min_polish_chars_spin.setToolTip(
            "識別文字達到此字數先會送 LLM 潤色；未達門檻直接輸出原文，跳過潤色。"
        )
        param_form.addRow("字數門檻：", self._min_polish_chars_spin)

        self._failover_cb = QCheckBox("主服務商失敗時改用其他已填 Key 的服務商")
        self._failover_cb.setToolTip(
            "預設關閉。開啟後，主服務商失敗時會把同一段逐字稿改送給其他已填 API Key\n"
            "的服務商 —— 資料會離開你原本指定的收件方，請確認可接受再開啟。"
        )
        param_form.addRow("跨服務商降級：", self._failover_cb)

        self._stop_key_combo = ShortcutInput()
        param_form.addRow("停止鍵：", self._stop_key_combo)

        self._preview_payload_btn, self._reset_params_btn = self._generation_actions(
            param_form, self._on_preview_llm_payload, self._on_reset_llm_params,
        )
        layout.addWidget(param_group)

        # ── 重新潤色群組 ──────────────────────────
        repolish_group = QGroupBox("重新潤色")
        repolish_layout = QVBoxLayout(repolish_group)

        repolish_form = QFormLayout()
        repolish_layout.addLayout(repolish_form)

        # 使用普通 QComboBox 來正確處理「與主服務商相同」選項
        self._repolish_provider_combo = QComboBox()
        self._repolish_provider_combo.addItem("與主服務商相同", "")
        # always_include：已設定的 repolish_provider 即使白名單外也要顯示，避免 Save 靜默清空
        for pkey, pname in visible_provider_entries(
            self._config.llm.providers,
            always_include=(self._config.llm.repolish_provider,),
        ):
            self._repolish_provider_combo.addItem(pname, pkey)
        self._repolish_provider_combo.currentIndexChanged.connect(self._on_repolish_provider_index_changed)
        repolish_form.addRow("服務商：", self._repolish_provider_combo)

        # 重新潤色專用字段（與主服務商相同時隱藏）
        self._repolish_fields_widget = QWidget()
        repolish_fields_layout = QFormLayout(self._repolish_fields_widget)
        repolish_fields_layout.setContentsMargins(0, 0, 0, 0)

        (self._repolish_api_url_input, self._repolish_api_key_input,
         self._toggle_repolish_key_btn) = self._provider_inputs(repolish_fields_layout)

        self._repolish_model_input = QComboBox(editable=True)
        self._repolish_model_input.lineEdit().setPlaceholderText("模型名稱")
        repolish_fields_layout.addRow("模型：", self._repolish_model_input)

        # 重新潤色測試連接（同主服務商可編輯事項一致 —— 用戶回報「重新潤色
        # 無法進行測試」。揀咗獨立供應商先顯示；「與主服務商相同」時隱藏）。
        self._repolish_test_btn, self._repolish_test_result_label = self._test_actions(
            repolish_fields_layout, self._on_repolish_test_connection,
        )
        repolish_layout.addWidget(self._repolish_fields_widget)

        # ── 重新潤色生成參數（同主服務商一模一樣，獨立可調）──
        #   揀咗獨立重新潤色供應商先顯示；「與主服務商相同」時隱藏成組。
        self._repolish_params_widget = QWidget()
        repolish_params_layout = QFormLayout(self._repolish_params_widget)
        repolish_params_layout.setContentsMargins(0, 0, 0, 0)

        self._add_generation_fields(repolish_params_layout, "repolish_")

        self._repolish_preview_btn, self._repolish_reset_params_btn = self._generation_actions(
            repolish_params_layout, self._on_preview_repolish_payload, self._on_reset_repolish_params,
        )
        repolish_layout.addWidget(self._repolish_params_widget)

        layout.addWidget(repolish_group)
        layout.addStretch()

        self._provider_combo.provider_changed.connect(self._on_provider_changed)

        return self._scrollable_settings(page)

    # ─────────────────────────────────────────────
    #  頁籤 3：輸出
    # ─────────────────────────────────────────────

    def _build_output_tab(self) -> QWidget:
        """建構輸出設定頁籤。"""
        page = QWidget()
        form = QFormLayout(page)

        self._paste_mode_check = QCheckBox("使用粘貼模式輸出（Ctrl+V）")
        form.addRow(self._paste_mode_check)

        self._restore_clip_check = QCheckBox("輸出後恢復剪貼板原內容")
        form.addRow(self._restore_clip_check)
        self._restore_clip_delay = QDoubleSpinBox(minimum=0.5, maximum=5.0, singleStep=0.1, suffix=" 秒")
        self._restore_clip_check.toggled.connect(self._restore_clip_delay.setEnabled)
        form.addRow("剪貼板還原延遲：", self._restore_clip_delay)

        self._trad_convert_check = QCheckBox("簡體轉繁體")
        form.addRow(self._trad_convert_check)

        self._locale_combo = QComboBox()
        self._locale_combo.addItems(["zh-hk", "zh-tw", "zh-hans"])
        form.addRow("繁體地區：", self._locale_combo)

        self._format_num_check = QCheckBox("數字格式化（一百→100）")
        form.addRow(self._format_num_check)

        self._format_spell_check = QCheckBox("英文拼寫格式化")
        form.addRow(self._format_spell_check)

        self._punc_strip_check = QCheckBox("移除標點符號", toolTip='關閉時保留所有標點；開啟後依下方範圍移除自訂標點。')
        form.addRow(self._punc_strip_check)

        self._punc_scope_combo = QComboBox()
        self._punc_scope_combo.addItem("僅末尾", "trailing")
        self._punc_scope_combo.addItem("全文", "all")
        self._punc_scope_combo.setToolTip(
            "僅末尾：只去掉句尾標點（如「你好，」→「你好」）。\n"
            "全文：去掉文字中所有自訂標點（連句中逗號都移除）。"
        )
        form.addRow("移除範圍：", self._punc_scope_combo)

        self._trash_punc_input = QLineEdit(placeholderText='要移除的標點符號')
        form.addRow("標點字元：", self._trash_punc_input)

        # 未勾選「移除標點符號」時，範圍與字元設定灰掉
        self._punc_strip_check.toggled.connect(self._punc_scope_combo.setEnabled)
        self._punc_strip_check.toggled.connect(self._trash_punc_input.setEnabled)

        self._show_indicator_check = QCheckBox("錄音時顯示桌面浮窗")
        self._show_indicator_check.setToolTip(
            "顯示錄音 / 識別 / 潤色狀態的半透明浮窗。\n"
            "預設貼齊「滑鼠所在螢幕」的底部中央，可用左鍵拖到任意位置。"
        )
        form.addRow(self._show_indicator_check)

        # 位置由 VoiceApp 擁有，此按鈕即時生效而非等「儲存」，故需回饋令用戶
        # 確認已生效（浮窗當下通常不可見，撳完會完全冇反應）
        self._indicator_reset_btn = QPushButton(_RESET_INDICATOR_TEXT, toolTip='清除拖動過的自訂位置（即時生效，不需按儲存）。')
        self._indicator_reset_btn.clicked.connect(self._on_indicator_reset_clicked)
        form.addRow(self._indicator_reset_btn)

        self._reset_feedback_timer = QTimer(self, singleShot=True)
        self._reset_feedback_timer.timeout.connect(
            lambda: self._indicator_reset_btn.setText(_RESET_INDICATOR_TEXT)
        )

        return page

    @Slot()
    def _on_indicator_reset_clicked(self) -> None:
        """發出重置請求並短暫改按鈕文字作回饋（單例 timer，重複點擊會續期）。"""
        self.indicator_reset_requested.emit()
        self._indicator_reset_btn.setText(_RESET_INDICATOR_DONE_TEXT)
        self._reset_feedback_timer.start(_RESET_FEEDBACK_MS)

    # ─────────────────────────────────────────────
    #  頁籤 4：關於
    # ─────────────────────────────────────────────

    def _build_about_tab(self) -> QWidget:
        """建構關於頁籤。"""
        page = QWidget()
        layout = QVBoxLayout(page)

        title = QLabel(f"州州語音 v{self._config.version}", styleSheet='font-size: 18px; font-weight: bold;')
        layout.addWidget(title)

        desc = QLabel(
            "Windows 廣東話語音輸入工具，預設本機識別\n"
            "按住快捷鍵說話，鬆開即輸入文字到任意應用程式。"
        )
        desc.setWordWrap(True)
        layout.addWidget(desc)

        license_group = QGroupBox("開源組件授權")
        license_layout = QVBoxLayout(license_group)

        licenses_text = QTextBrowser(openExternalLinks=True)
        licenses_text.setHtml(
            "<ul>"
            "<li><b>sherpa-onnx</b> — Apache 2.0</li>"
            "<li><b>PySide6</b> — LGPLv3</li>"
            "<li><b>pynput</b> — LGPLv3</li>"
            "<li><b>sounddevice</b> — MIT</li>"
            "<li><b>OpenCC</b> — Apache 2.0</li>"
            "<li><b>NumPy</b> — BSD-3-Clause</li>"
            "</ul>"
        )
        licenses_text.setMaximumHeight(160)
        license_layout.addWidget(licenses_text)
        layout.addWidget(license_group)

        link = QLabel(f'<a href="{PROJECT_URL}">GitHub 專案頁面</a>', openExternalLinks=True)
        link.setTextFormat(Qt.TextFormat.RichText)
        layout.addWidget(link)

        # ── 贊助支持 ──────────────────────────────
        donate_group = QGroupBox("贊助支持")
        donate_layout = QVBoxLayout(donate_group)

        donate_hint = QLabel(
            "州州語音免費開源，由業餘時間維護。\n"
            "如果幫到你，歡迎請我飲杯咖啡 ☕，畀啲動力我繼續更新 🙏"
        )
        donate_hint.setWordWrap(True)
        donate_layout.addWidget(donate_hint)

        donate_btn = QPushButton("💛  贊助支持作者")
        donate_btn.setFixedWidth(160)
        donate_btn.setToolTip("開啟贊助頁面（PayMe 一掃即過數）")
        donate_btn.clicked.connect(self._open_donate_page)
        donate_layout.addWidget(donate_btn)

        layout.addWidget(donate_group)

        mic_test_btn = QPushButton("測試麥克風")
        mic_test_btn.setFixedWidth(120)
        mic_test_btn.clicked.connect(self.mic_test_requested.emit)
        layout.addWidget(mic_test_btn)

        layout.addStretch()
        return page

    def _open_donate_page(self) -> None:
        """以系統瀏覽器開啟官網贊助區（含 PayMe 一鍵過數連結）。"""
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices

        QDesktopServices.openUrl(QUrl(DONATE_URL))
        logger.info("開啟贊助頁面：%s", DONATE_URL)

    # ─────────────────────────────────────────────
    #  載入 / 讀取配置
    # ─────────────────────────────────────────────

    def _load_from_config(self, config: AppConfig) -> None:
        """將 AppConfig 的值填入所有 UI 控件。"""
        self._load_qwen_settings(config.asr.qwen)
        self._openrouter_asr_model.setEditText(config.asr.openrouter.model)
        self._openrouter_asr_key.setText(config.asr.openrouter.api_key)
        self._asr_provider.setCurrentIndex(self._asr_provider.findData(config.asr.provider))
        self._show_asr_provider_settings()
        sc = config.shortcut
        self._key_input.set_key(sc.key)
        self._threshold_spin.setValue(sc.threshold)
        self._suppress_check.setChecked(sc.suppress)
        self._repolish_key_input.set_key(sc.repolish_key)
        self._repolish_instant_combo.setCurrentIndex(0 if sc.repolish_instant else 1)

        self._polish_selection_key_input.set_key(sc.polish_selection_key)
        self._polish_selection_instant_combo.setCurrentIndex(0 if sc.polish_selection_instant else 1)

        llm = config.llm
        # 重建置頂模型快取（各 provider 獨立，容錯讀取）
        self._pinned_store = {
            pk: list(pv.get("pinned_models", []))
            for pk, pv in llm.providers.items()
        }
        # 重建批量測速選取快取（各 provider 獨立，容錯讀取；非 list 視為空）
        self._benchmark_store = {
            pk: list(bm) if isinstance(bm := pv.get("benchmark_models"), list) else []
            for pk, pv in llm.providers.items()
        }
        self._llm_enabled_check.setChecked(llm.enabled)

        # 阻塞信號，防止觸發 _on_provider_changed 把空值寫入快取
        self._provider_combo.blockSignals(True)
        self._provider_combo.set_provider_key(llm.active_provider)
        self._provider_combo.blockSignals(False)

        self._current_provider_key = llm.active_provider
        self._load_generation_fields(llm)
        self._output_token_cap.setValue(llm.output_token_cap)
        self._polish_timeout_spin.setValue(int(llm.polish_timeout))
        self._min_polish_chars_spin.setValue(llm.min_polish_chars)
        self._failover_cb.setChecked(llm.allow_provider_failover)
        self._stop_key_combo.set_key(llm.stop_key)

        self._sync_provider_fields(llm.active_provider)

        # 重新潤色服務商
        combo = self._repolish_provider_combo
        combo.blockSignals(True)
        combo.setCurrentIndex(max(0, combo.findData(llm.repolish_provider)))
        combo.blockSignals(False)
        self._on_repolish_provider_index_changed(combo.currentIndex())
        self._load_generation_fields(llm, "repolish_")

        # 重新潤色角色（在 RoleTab 中）
        self._tab_role.refresh_repolish_role_combo(llm.repolish_role)

        self._max_recording_spin.setValue(config.audio.max_recording_seconds)
        self._server_enabled_check.setChecked(config.server.enabled)
        self._server_lite_check.setChecked(config.server.lite)
        self._server_lite_check.setEnabled(config.server.enabled)
        self._server_port_spin.setValue(config.server.port)
        self._server_port_spin.valueChanged.emit(config.server.port)

        out = config.output
        self._paste_mode_check.setChecked(out.paste_mode)
        self._restore_clip_check.setChecked(out.restore_clip)
        self._restore_clip_delay.setValue(out.restore_clip_delay)
        self._restore_clip_delay.setEnabled(out.restore_clip)
        self._trad_convert_check.setChecked(out.traditional_convert)

        locale_idx = self._locale_combo.findText(out.traditional_locale)
        if locale_idx >= 0:
            self._locale_combo.setCurrentIndex(locale_idx)

        self._format_num_check.setChecked(out.format_num)
        self._format_spell_check.setChecked(out.format_spell)
        self._trash_punc_input.setText(out.trash_punc)

        strip_on = out.punc_strip_mode != "off"
        self._punc_strip_check.setChecked(strip_on)
        scope = out.punc_strip_mode if strip_on else "trailing"
        scope_idx = self._punc_scope_combo.findData(scope)
        if scope_idx >= 0:
            self._punc_scope_combo.setCurrentIndex(scope_idx)
        # 初始 enable 狀態（toggled 信號只在變更時觸發，故顯式設定）
        self._punc_scope_combo.setEnabled(strip_on)
        self._trash_punc_input.setEnabled(strip_on)

        # 浮窗只讀開關；座標與模式由 VoiceApp 擁有，設定頁不碰
        self._show_indicator_check.setChecked(config.ui.show_indicator)

        # 熱詞頁籤
        self._tab_hotword.load_config(config.hotword)

        # 錄音歷史頁籤
        self._tab_history.load_config(config)
        self._tab_history.refresh_roles(
            config.llm.custom_roles,
            config.llm.builtin_overrides,
            config.llm.active_role if config.llm.enabled else "",
        )

    # ─────────────────────────────────────────────
    #  服務商切換邏輯
    # ─────────────────────────────────────────────

    def _on_provider_changed(self, new_key: str) -> None:
        """切換服務商時，先保存舊欄位再載入新服務商的值。"""
        old_key = self._current_provider_key
        if old_key:
            self._provider_cache_store[old_key] = {
                "api_key": self._api_key_input.text(),
                "model": self._model_input.currentText(),
                "api_url": self._api_url_input.text(),
            }
        self._current_provider_key = new_key
        self._sync_provider_fields(new_key)
        self._maybe_fetch_models()

    def _sync_provider_fields(self, provider_key: str) -> None:
        """將指定服務商的 API Key 和模型填入，下拉載入 API 模型清單（快取）+ 歷史。

        若快取過期且已有 API Key，背景抓取最新清單（不卡 UI）。
        """
        self._current_provider_key = provider_key
        provider = self._config.llm.providers.get(provider_key, {})
        cached = self._provider_cache_store.get(provider_key)

        if cached is not None:
            api_key = cached.get("api_key", "")
            model = cached.get("model", "")
            api_url = cached.get("api_url", "")
        else:
            api_key = provider.get("api_key", "")
            model = provider.get("model", "")
            api_url = provider.get("api_url", "")

        self._api_key_input.blockSignals(True)
        self._api_key_input.setText(api_key)
        self._api_url_input.setText(api_url)
        self._api_key_input.blockSignals(False)

        # 模型下拉：API 清單（快取）為主，歷史補上不重複者
        # 注意：此處只「讀快取」，不主動抓網路。背景抓取由 _maybe_fetch_models()
        # 在「打開設定頁 / 切換供應商」時觸發（避免 app 啟動載入設定就連網）。
        history = list(provider.get("model_history", []))
        self._populate_model_combo(self._model_input, provider_key, history, model)

    def _populate_model_combo(
        self, combo: QComboBox, provider_key: str,
        history: list[str], current_text: str,
    ) -> None:
        """填充下拉：置頂模型排最前 → 分隔線 → API 清單 + 歷史（去重）。保留當前選字。"""
        from llm import model_cache
        fetched, _age = model_cache.get(provider_key)
        pinned = [m for m in self._pinned_store.get(provider_key, []) if m]
        # 其餘 = API 清單 + 歷史，去重且排除已置頂者
        rest: list[str] = []
        seen: set[str] = set(pinned)
        for m in [*(fetched or []), *history]:
            if m and m not in seen:
                seen.add(m)
                rest.append(m)
        combo.blockSignals(True)
        combo.clear()
        if pinned:
            combo.addItems(pinned)
            if rest:
                combo.insertSeparator(combo.count())
        if rest:
            combo.addItems(rest)
        combo.setCurrentText(current_text)
        combo.blockSignals(False)
        if combo is self._model_input:
            self._sync_pin_button()

    def _sync_pin_button(self) -> None:
        """根據當前模型是否已置頂，更新 📌 按鈕按下態。"""
        model = self._model_input.currentText().strip()
        pinned = self._pinned_store.get(self._current_provider_key, [])
        self._pin_model_btn.blockSignals(True)
        self._pin_model_btn.setChecked(bool(model) and model in pinned)
        self._pin_model_btn.blockSignals(False)

    def _on_toggle_pin_model(self) -> None:
        """置頂 / 取消置頂當前模型（之後重填下拉，置頂者排最前）。"""
        provider_key = self._current_provider_key
        model = self._model_input.currentText().strip()
        if not provider_key or not model:
            self._sync_pin_button()  # 還原按鈕態（無有效模型時不置頂）
            return
        pinned = list(self._pinned_store.get(provider_key, []))
        if model in pinned:
            pinned.remove(model)
        else:
            pinned.insert(0, model)
        self._pinned_store[provider_key] = pinned
        history = list(
            self._config.llm.providers.get(provider_key, {}).get("model_history", [])
        )
        # 重填下拉（保留當前選字）；內部會同步 📌 按鈕態
        self._populate_model_combo(self._model_input, provider_key, history, model)

    def showEvent(self, event) -> None:  # noqa: N802 — Qt override
        """設定面板顯示時，自動抓當前供應商的模型清單（若快取過期）。"""
        super().showEvent(event)
        self._maybe_fetch_models()

    def _maybe_fetch_models(self) -> None:
        """當前 provider 快取過期且有 key/url → 背景抓取（不卡 UI）。"""
        from llm import model_cache
        provider_key = self._current_provider_key
        if not provider_key or not model_cache.is_stale(provider_key):
            return
        api_url = self._api_url_input.text().strip()
        api_key = self._api_key_input.text().strip()
        if api_key and api_url:
            self._start_model_fetch(provider_key, api_url, api_key)

    def _start_model_fetch(
        self, provider_key: str, api_url: str, api_key: str,
    ) -> None:
        """背景執行緒抓取模型清單；完成後經 _models_fetched 信號回主線程。"""
        if provider_key in self._fetching_models:
            return
        self._fetching_models.add(provider_key)

        def _worker() -> None:
            from llm.model_fetcher import fetch_models
            from llm.provider import ProviderInfo
            try:
                models = fetch_models(ProviderInfo(
                    key=provider_key, name=provider_key,
                    api_url=api_url, api_key=api_key, model="", enabled=True,
                ))
                self._models_fetched.emit(provider_key, models, "")
            except Exception as err:  # noqa: BLE001 — 任何失敗都回報給 UI
                from utils.secrets import redact
                # 防禦性 redact：訊息會進 log 也會顯示在設定頁
                self._models_fetched.emit(provider_key, [], redact(str(err), api_key))

        import threading
        threading.Thread(target=_worker, daemon=True).start()

    def _on_models_fetched(
        self, provider_key: str, models: list, error: str,
    ) -> None:
        """背景抓取完成（主線程 slot）。"""
        self._fetching_models.discard(provider_key)
        self._refresh_models_btn.setEnabled(True)

        if error:
            logger.info("模型清單抓取失敗 (%s): %s", provider_key, error)
            if provider_key == self._current_provider_key:
                self._test_result_label.setStyleSheet(
                    "font-size: 11px; color: #d32f2f;"
                )
                self._test_result_label.setText(f"模型更新失敗：{error}")
            return

        from llm import model_cache
        model_cache.set(provider_key, models)
        logger.info("模型清單已更新 (%s): %d 個", provider_key, len(models))

        # 若使用者仍停在該 provider，刷新下拉（保留當前選字）
        if provider_key == self._current_provider_key:
            history = list(
                self._config.llm.providers.get(provider_key, {}).get(
                    "model_history", []
                )
            )
            self._populate_model_combo(
                self._model_input, provider_key, history,
                self._model_input.currentText(),
            )
            self._test_result_label.setStyleSheet(
                "font-size: 11px; color: #4CAF50;"
            )
            self._test_result_label.setText(f"已更新 {len(models)} 個模型")

    def _on_refresh_models_clicked(self) -> None:
        """手動更新模型清單（忽略 TTL）。"""
        provider_key = self._provider_combo.get_provider_key()
        api_url = self._api_url_input.text().strip()
        api_key = self._api_key_input.text().strip()
        if not api_key or not api_url:
            self._test_result_label.setStyleSheet(
                "font-size: 11px; color: #d32f2f;"
            )
            self._test_result_label.setText("請先填 API URL 與 API Key")
            return
        self._refresh_models_btn.setEnabled(False)
        self._test_result_label.setStyleSheet("font-size: 11px; color: #888;")
        self._test_result_label.setText("更新模型中…")
        self._start_model_fetch(provider_key, api_url, api_key)

    def _save_current_provider_fields(self) -> None:
        """將目前 API Key / Model 欄位的值暫存到快取。"""
        key = self._current_provider_key
        if key:
            self._provider_cache_store[key] = {
                "api_key": self._api_key_input.text().strip(),
                "model": self._model_input.currentText(),
                "api_url": self._api_url_input.text(),
            }

    def _build_updated_providers(self) -> Dict[str, Dict[str, Any]]:
        """構建更新後的 providers 字典，將快取合併回原始 providers，並更新模型歷史。"""
        self._save_current_provider_fields()

        providers: Dict[str, Dict[str, Any]] = {
            k: dict(v) for k, v in self._config.llm.providers.items()
        }
        for pkey, cached in self._provider_cache_store.items():
            if pkey in providers:
                providers[pkey] = {**providers[pkey], **cached}
                new_model = cached.get("model", "").strip()

                if pkey == self._current_provider_key:
                    # 當前 provider：從 QComboBox 下拉項讀取 model_history
                    # （使用者的刪除/重置操作已反映在 UI 控件中）
                    # 過濾分隔線（置頂產生的 itemText=""），避免空字串污染 model_history
                    ui_items = [
                        t for i in range(self._model_input.count())
                        if (t := self._model_input.itemText(i).strip())
                    ]
                    if new_model and new_model not in ui_items:
                        ui_items.insert(0, new_model)
                    providers[pkey]["model_history"] = ui_items[:10]
                elif new_model:
                    # 非當前 provider：沿用原 config 歷史，僅插入新模型
                    history: list = list(providers[pkey].get("model_history", []))
                    if new_model in history:
                        history.remove(new_model)
                    history.insert(0, new_model)
                    providers[pkey]["model_history"] = history[:10]

        # 寫回各 provider 的置頂模型（涵蓋只置頂、未改其他欄位的 provider）
        for pkey, pinned in self._pinned_store.items():
            if pkey in providers:
                providers[pkey]["pinned_models"] = list(pinned)

        # 寫回各 provider 的批量測速選取模型
        for pkey, bench in self._benchmark_store.items():
            if pkey in providers:
                providers[pkey]["benchmark_models"] = list(bench)

        return providers

    # ─────────────────────────────────────────────
    #  重置 / 刪除供應商設定
    # ─────────────────────────────────────────────

    def _on_reset_provider(self) -> None:
        """重置當前供應商為預設值。"""
        from PySide6.QtWidgets import QMessageBox
        from utils.config import DEFAULT_PROVIDERS

        key = self._current_provider_key
        defaults = DEFAULT_PROVIDERS.get(key)
        if not defaults:
            return
        if QMessageBox.question(
            self, "確認重置", f"確定重置「{defaults['name']}」的所有設定？"
        ) != QMessageBox.StandardButton.Yes:
            return
        self._api_url_input.setText(defaults["api_url"])
        self._api_key_input.setText(defaults["api_key"])
        self._model_input.clear()
        self._model_input.setCurrentText(defaults["model"])
        # 清除快取（不修改 self._config，等 Save 時統一更新）
        self._provider_cache_store.pop(key, None)
        logger.info("已重置供應商: %s", key)

    # 兩個獨立表單共用欄位規格及讀寫規則，保留原有 Qt 控件名稱。
    _NUMERIC_FIELDS = (
        ("temperature", "temperature", "Temperature", 0, 2, 0.1, 1),
        ("max_tokens", "max_tokens", "Max Tokens", 128, 4096, 128, 0),
        ("top_p", "top_p", "Top P", 0, 1, 0.05, 2),
        ("frequency_penalty", "freq_penalty", "Frequency Penalty", -2, 2, 0.1, 1),
        ("presence_penalty", "pres_penalty", "Presence Penalty", -2, 2, 0.1, 1),
    )

    @staticmethod
    def _test_actions(form, test, *actions):
        row = QHBoxLayout()
        start = QPushButton("測試連接", clicked=test)
        start.setFixedWidth(100)
        for button in (start, *actions):
            row.addWidget(button)
        # 服務商回應只顯示純文字。
        label = QLabel(wordWrap=True, styleSheet="font-size: 11px;", textFormat=Qt.TextFormat.PlainText)
        row.addWidget(label, stretch=1)
        form.addRow(row)
        return start, label

    @staticmethod
    def _generation_actions(form, preview, reset):
        row = QHBoxLayout()
        row.addStretch()
        show = QPushButton("預覽實際請求", clicked=preview, toolTip="預覽不收費。按「發送測試」才會呼叫模型。")
        restore = QPushButton("恢復預設值", clicked=reset, toolTip="保留服務商、金鑰、模型、角色及輸出硬上限。")
        for button in (show, restore):
            button.setFixedWidth(110)
            row.addWidget(button)
        form.addRow(row)
        return show, restore

    def _add_generation_fields(self, form: QFormLayout, prefix: str = "") -> None:
        for _, name, label, low, high, step, decimals in self._NUMERIC_FIELDS:
            spin = QDoubleSpinBox() if decimals else QSpinBox()
            spin.setRange(low, high)
            spin.setSingleStep(step)
            if decimals:
                spin.setDecimals(decimals)
            setattr(self, f"_{prefix}{name}_spin", spin)
            form.addRow(label + "：", spin)
        sample = QCheckBox("啟用隨機採樣 (do_sample)", toolTip='未調整的採樣設定由模型決定，預覽可查看會送出的參數。')
        thinking = QComboBox()
        for level, label in (("", "不指定"), ("off", "關閉"), ("low", "低"), ("medium", "中"), ("high", "高")):
            thinking.addItem(label, userData=level)
        thinking.setToolTip("僅已知模型傳送思考設定。思考可能增加等待時間及費用。")
        extra = QLineEdit(placeholderText='{"thinking_budget": 8192, "top_k": 40}')
        extra.setToolTip("手動 JSON 可覆蓋生成參數，仍受每次輸出硬上限限制。")
        setattr(self, f"_{prefix}do_sample_check", sample)
        setattr(self, f"_{prefix}thinking_combo", thinking)
        setattr(self, f"_{prefix}extra_params_edit", extra)
        form.addRow("", sample)
        form.addRow("思考深度：", thinking)
        form.addRow("額外參數：", extra)

    def _generation_values(self, prefix: str = "") -> dict:
        return {
            **{key: getattr(self, f"_{prefix}{name}_spin").value()
               for key, name, *_ in self._NUMERIC_FIELDS},
            "do_sample": getattr(self, f"_{prefix}do_sample_check").isChecked(),
            "thinking_depth": getattr(self, f"_{prefix}thinking_combo").currentData() or "",
            "extra_params_json": getattr(self, f"_{prefix}extra_params_edit").text().strip(),
        }

    def _load_generation_fields(self, llm: LLMConfig, prefix: str = "") -> None:
        for key, name, *_ in self._NUMERIC_FIELDS:
            getattr(self, f"_{prefix}{name}_spin").setValue(getattr(llm, prefix + key))
        getattr(self, f"_{prefix}do_sample_check").setChecked(getattr(llm, prefix + "do_sample"))
        combo = getattr(self, f"_{prefix}thinking_combo")
        combo.setCurrentIndex(max(0, combo.findData(getattr(llm, prefix + "thinking_depth"))))
        getattr(self, f"_{prefix}extra_params_edit").setText(getattr(llm, prefix + "extra_params_json"))

    @classmethod
    def _default_llm_params(cls) -> dict:
        fresh = LLMConfig()
        keys = [row[0] for row in cls._NUMERIC_FIELDS]
        keys.extend(("do_sample", "polish_timeout", "min_polish_chars", "thinking_depth", "extra_params_json"))
        return {key: getattr(fresh, key) for key in keys}

    def _on_reset_llm_params(self) -> None:
        self._reset_generation("")

    def _on_reset_repolish_params(self) -> None:
        self._reset_generation("repolish_")

    def _reset_generation(self, prefix: str) -> None:
        from PySide6.QtWidgets import QMessageBox

        title = "重新潤色" if prefix else "主模型"
        if QMessageBox.question(
            self, "確認重置", f"確定重置{title}生成參數？\n保留供應商、金鑰、模型、角色及輸出硬上限。",
        ) == QMessageBox.StandardButton.Yes:
            self._load_generation_fields(LLMConfig(), prefix)
            if not prefix:
                defaults = self._default_llm_params()
                self._polish_timeout_spin.setValue(int(defaults["polish_timeout"]))
                self._min_polish_chars_spin.setValue(defaults["min_polish_chars"])

    def _on_delete_model_history(self) -> None:
        """刪除當前選中的模型歷史記錄（只更新 UI，不修改 live config）。"""
        idx = self._model_input.currentIndex()
        if idx < 0:
            return
        removed = self._model_input.currentText()
        self._model_input.removeItem(idx)
        # 不直接修改 self._config.llm.providers — Save 時由
        # _build_updated_providers 從 UI 下拉內容重建 model_history
        logger.info("已刪除模型歷史: %s (provider=%s)", removed, self._current_provider_key)

    # ─────────────────────────────────────────────
    #  測試 LLM 連接
    # ─────────────────────────────────────────────

    def _preview_llm_fields(self) -> LLMConfig:
        return LLMConfig(**self._generation_values(), output_token_cap=self._output_token_cap.value())

    def _preview_repolish_fields(self) -> LLMConfig:
        return LLMConfig(**self._generation_values("repolish_"), output_token_cap=self._output_token_cap.value())

    def _provider_fields(self, repolish: bool):
        if repolish:
            return (
                self._repolish_provider_combo.currentData() or self._config.llm.active_provider,
                self._repolish_api_url_input.text().strip(), self._repolish_api_key_input.text().strip(),
                self._repolish_model_input.currentText().strip(),
            )
        return (
            self._provider_combo.get_provider_key(), self._api_url_input.text().strip(),
            self._api_key_input.text().strip(), self._model_input.currentText().strip(),
        )

    def _on_preview_repolish_payload(self) -> None:
        self._preview_payload(True)

    def _on_preview_llm_payload(self) -> None:
        self._preview_payload(False)

    def _preview_payload(self, repolish: bool) -> None:
        from PySide6.QtWidgets import QMessageBox

        from gui.widgets.llm_inspector import LLMInspectorDialog, build_summary
        from llm.provider import ProviderInfo

        key, url, secret, model = self._provider_fields(repolish)
        if not model:
            QMessageBox.warning(self, "預覽請求", "請先輸入模型名稱。")
            return
        name = self._config.llm.providers.get(key, {}).get("name") or key
        llm = self._preview_repolish_fields() if repolish else self._preview_llm_fields()
        provider = ProviderInfo(key, name, url, secret, model)
        dialog = LLMInspectorDialog(
            build_summary(llm, key, name, model),
            send_test=self._make_send_test(llm, provider) if provider.is_available else None,
        )
        dialog.exec()

    @staticmethod
    def _make_send_test(llm: LLMConfig, provider):
        from llm.client import LLMClient
        from llm.thinking import translate_thinking
        from utils.config import parse_extra_params

        def do(should_cancel):
            client = LLMClient(
                provider, temperature=llm.temperature, max_tokens=llm.max_tokens,
                top_p=llm.top_p, frequency_penalty=llm.frequency_penalty,
                presence_penalty=llm.presence_penalty, do_sample=llm.do_sample,
                thinking_params=translate_thinking(provider.key, provider.model, llm.thinking_depth).params,
                extra_params=parse_extra_params(llm.extra_params_json), output_token_cap=llm.output_token_cap,
            )
            meta: dict[str, Any] = {}
            t0 = time.monotonic()
            gen, warnings = client.chat_with_warnings(
                [{"role": "user", "content": "請只回答「好」。"}], meta=meta, should_stop=should_cancel,
            )
            has_text = False
            for chunk in gen:
                has_text |= bool(chunk.strip())
                if should_cancel():
                    gen.close()
                    return {"status": "已取消", "elapsed": time.monotonic() - t0}
            result = {
                "status": 200, "thinking_chars": meta.get("reasoning_chars", 0),
                "elapsed": time.monotonic() - t0, "warnings": list(warnings),
            }
            if meta.get("stopped"):
                result["status"] = "已取消"
            elif not has_text or meta.get("finish_reason") not in (None, "", "stop"):
                result["error"] = "沒有收到完整文字回覆"
            return result

        return do

    def _on_test_connection(self) -> None:
        self._start_connection_test(False)

    def _on_repolish_test_connection(self) -> None:
        self._start_connection_test(True)

    def _start_connection_test(self, repolish: bool) -> None:
        key, url, secret, model = self._provider_fields(repolish)
        for value, message in ((secret, "請先輸入 API Key"), (url, "服務商 API URL 為空"), (model, "請先輸入模型名稱")):
            if not value:
                self._finish_connection_test(repolish, "#d32f2f", message)
                return
        self._finish_connection_test(repolish, "#888", "正在測試...")
        button = self._repolish_test_btn if repolish else self._test_btn
        button.setEnabled(False)
        try:
            threading.Thread(
                target=self._run_connection_test, daemon=True, name="llm-connection-test",
                args=(key, url, secret, model, repolish, self._output_token_cap.value()),
            ).start()
        except RuntimeError:
            self._finish_connection_test(repolish, "#d32f2f", "無法啟動測試")

    def _run_repolish_test(self, api_url: str, api_key: str, model: str) -> None:
        self._run_connection_test(self._provider_fields(True)[0], api_url, api_key, model,
                                  True, self._output_token_cap.value(), dispatch=False)

    def _run_connection_test(self, key, url, secret, model, repolish, cap, dispatch=True):
        from llm.client import LLMClient
        from llm.provider import ProviderInfo
        from utils.secrets import redact

        try:
            provider = ProviderInfo(key=key, name="test", api_url=url, api_key=secret, model=model, enabled=True)
            client = LLMClient(provider, timeout=10, output_token_cap=cap)
            success, message, elapsed = client.test_connection(timeout=10)
            color = "#4CAF50" if success else "#d32f2f"
            text = f"{model}｜{elapsed:.2f} 秒｜{message}"
        except Exception as err:
            color, text = "#d32f2f", redact(f"測試異常：{err}", secret)
        if not dispatch:
            self._finish_connection_test(repolish, color, text)
            return
        try:
            QMetaObject.invokeMethod(
                self, "_finish_connection_test", Qt.ConnectionType.QueuedConnection,
                Q_ARG(bool, repolish), Q_ARG(str, color), Q_ARG(str, text),
            )
        except RuntimeError:
            pass  # 視窗已關閉

    @Slot(bool, str, str)
    def _finish_connection_test(self, repolish: bool, color: str, text: str) -> None:
        label = self._repolish_test_result_label if repolish else self._test_result_label
        button = self._repolish_test_btn if repolish else self._test_btn
        label.setStyleSheet(f"font-size: 11px; color: {color};")
        label.setText(text)
        button.setEnabled(True)

    def _on_benchmark_clicked(self) -> None:
        """打開批量測速對話框：勾選模型 → 批量測試 → 按最快排序。"""
        provider_key = self._provider_combo.get_provider_key()
        api_url = self._api_url_input.text().strip()
        api_key = self._api_key_input.text().strip()

        if not api_key or not api_url:
            self._test_result_label.setStyleSheet("font-size: 11px; color: #d32f2f;")
            self._test_result_label.setText("請先填 API URL 與 API Key")
            return

        # 候選模型 = 當前下拉的全部項（排除置頂分隔線的空字串）
        candidates = [
            t for i in range(self._model_input.count())
            if (t := self._model_input.itemText(i).strip())
        ]
        if not candidates:
            self._test_result_label.setStyleSheet("font-size: 11px; color: #d32f2f;")
            self._test_result_label.setText("沒有可測試的模型")
            return

        dialog = LlmBenchmarkDialog(
            provider_key=provider_key,
            api_url=api_url,
            api_key=api_key,
            candidate_models=candidates,
            preselected=self._benchmark_store.get(provider_key) or [self._model_input.currentText().strip()],
            output_token_cap=self._output_token_cap.value(),
            parent=self,
        )
        accepted = dialog.exec()
        # 記住用戶的勾選（即使關閉也保存，下次自動還原）
        self._benchmark_store[provider_key] = dialog.selected_models
        # 套用最快：回填到模型下拉
        if accepted and dialog.chosen_model:
            self._model_input.setCurrentText(dialog.chosen_model)
            self._test_result_label.setStyleSheet("font-size: 11px; color: #4CAF50;")
            self._test_result_label.setText(f"已套用最快模型：{dialog.chosen_model}")

    # ─────────────────────────────────────────────
    #  API Key 顯示 / 隱藏
    # ─────────────────────────────────────────────

    @staticmethod
    def _provider_inputs(form: QFormLayout) -> tuple[QLineEdit, QLineEdit, QPushButton]:
        url = QLineEdit(placeholderText="https://api.example.com/v1")
        secret = QLineEdit(echoMode=QLineEdit.EchoMode.Password, placeholderText="輸入 API Key")
        button = QPushButton("顯示", checkable=True)
        button.setFixedWidth(50)

        def toggle(visible: bool) -> None:
            secret.setEchoMode(QLineEdit.EchoMode.Normal if visible else QLineEdit.EchoMode.Password)
            button.setText("隱藏" if visible else "顯示")

        button.toggled.connect(toggle)
        row = QHBoxLayout()
        row.addWidget(secret)
        row.addWidget(button)
        form.addRow("API URL：", url)
        form.addRow("API Key：", row)
        return url, secret, button

    # ─────────────────────────────────────────────
    #  重新潤色服務商切換
    # ─────────────────────────────────────────────

    @staticmethod
    def _resolve_repolish_model(llm, provider_key: str) -> str:
        """重新潤色模型欄應該顯示咩。

        揀返**同一個**服務商時要保留用戶為重新潤色揀嘅模型 —— 舊碼一律灌
        `provider["model"]`（主服務商模型），下拉一重建就蓋咗用戶設定，之後撳
        OK 靜默寫入 config（用戶回報「同我設定嘅有出入」，DEVLOG 2026-08-23）。
        真係換咗第二個服務商，先用該服務商嘅預設模型。
        """
        if not provider_key:
            return ""
        if provider_key == getattr(llm, "repolish_provider", ""):
            saved = getattr(llm, "repolish_model", "") or ""
            if saved:
                return saved
        return llm.providers.get(provider_key, {}).get("model", "") or ""

    def _on_repolish_provider_index_changed(self, index: int) -> None:
        """切換重新潤色服務商時，更新字段可見性和值。"""
        provider_key = self._repolish_provider_combo.itemData(index) or ""
        if not provider_key:
            # 選擇「與主服務商相同」時隱藏字段
            self._repolish_fields_widget.setVisible(False)
        else:
            # 顯示字段並填入該服務商的值（唯讀，修改需到主服務商設定）
            self._repolish_fields_widget.setVisible(True)
            provider = self._config.llm.providers.get(provider_key, {})
            self._repolish_api_url_input.setText(provider.get("api_url", ""))
            self._repolish_api_url_input.setReadOnly(True)
            self._repolish_api_key_input.setText(provider.get("api_key", ""))
            self._repolish_api_key_input.setReadOnly(True)

            # 重建模型下拉（API 清單 + 歷史）
            self._populate_model_combo(
                self._repolish_model_input, provider_key,
                list(provider.get("model_history", [])),
                self._resolve_repolish_model(self._config.llm, provider_key),
            )
        # 重新潤色生成參數：揀咗獨立供應商先顯示
        self._repolish_params_widget.setVisible(bool(provider_key))
