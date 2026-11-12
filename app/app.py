"""
CC語音 - 應用主類

協調所有模組的啟動、運行和關閉。
這是整個應用的中樞，按正確順序初始化各子系統，
並在退出時按相反順序清理資源。
"""

from __future__ import annotations

import ctypes
import os
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Optional

from app.lifecycle import LifecycleManager
from llm.deadline import PolishDeadline
from utils.config import AppConfig, ConfigManager, LLMConfig
from utils.logger import get_logger, setup_logging

if TYPE_CHECKING:
    from llm.processor import LLMProcessor

logger = get_logger("app")

# 模型基礎目錄（統一路徑解析）
from utils.paths import MODELS_DIR as _MODELS_BASE


def _merge_text_overlap_parts(parts: list[str], max_check: int = 50) -> str:
    """合併分段識別文字，去除相鄰段邊界的重疊字符。

    長錄音切段後各段首尾有重疊，直接拼接會重複。
    此函數逐對比較相鄰段的尾端與首端，找出最長精確匹配後去重拼接。
    """
    if not parts:
        return ""
    result = parts[0]
    for next_part in parts[1:]:
        if not next_part:
            continue
        n = min(len(result), len(next_part), max_check)
        overlap = 0
        for i in range(n, 0, -1):
            if result[-i:] == next_part[:i]:
                overlap = i
                break
        result = result + next_part[overlap:]
    return result


class _CancelledStop:
    """should_stop 包裝：保留 PolishDeadline 嘅 duck-type 介面，同時 OR 多一個「流程已取消」。

    llm.client 收到有效 delta（含推理模型思考輸出）會 duck-type 呼叫
    `should_stop.notify_progress()` 去重置停滯計時。若包裝冇曝露呢個方法，
    推理模型思考期嘅 reasoning_content 就唔會重置計時，會重蹈 2026-08-23
    誤殺推理模型嘅覆轍。故此處必須透傳 `notify_progress`，連同
    `stall_seconds`／`total_seconds`／`describe`／`reason` 等介面。
    """

    __slots__ = ("_deadline", "_abort")

    def __init__(self, deadline: PolishDeadline, abort_check: Callable[[], bool]) -> None:
        self._deadline = deadline
        self._abort = abort_check

    def __call__(self) -> bool:
        return self._deadline() or self._abort()

    def notify_progress(self) -> None:
        self._deadline.notify_progress()

    @property
    def reason(self) -> str:
        return self._deadline.reason

    @property
    def stall_seconds(self) -> float:
        return self._deadline.stall_seconds

    @property
    def total_seconds(self) -> float:
        return self._deadline.total_seconds

    def describe(self) -> str:
        return self._deadline.describe()


class AsrFailure(Enum):
    """ASR 識別失敗的原因（每種對應不同的使用者提示）。"""

    NOT_READY = "not_ready"   # 模型未載入或子進程未運行
    TIMEOUT = "timeout"       # 識別逾時
    ERROR = "error"           # 子進程回報錯誤或發生例外


_ASR_FAILURE_HINTS: dict[AsrFailure, str] = {
    AsrFailure.NOT_READY: "⚠ 語音模型未載入，請到 設定 → 語音識別 下載或選擇模型",
    AsrFailure.TIMEOUT: "⚠ 語音識別逾時，音頻已保留在錄音歷史",
    AsrFailure.ERROR: "⚠ 語音識別失敗",
}


@dataclass(frozen=True)
class AsrOutcome:
    """
    一次 ASR 識別的結果。

    區分「識別到空白」（使用者沒出聲，正常）與「識別不可用」（真的壞了），
    否則兩者都回 None，失敗會被靜默吞掉（R4）。
    """

    text: str = ""
    failure: Optional[AsrFailure] = None
    detail: str = ""

    @property
    def ok(self) -> bool:
        """是否為成功路徑（含識別到空白）。"""
        return self.failure is None

    @property
    def message(self) -> str:
        """給使用者看的提示文字。"""
        if self.failure is None:
            return ""
        hint = _ASR_FAILURE_HINTS[self.failure]
        return f"{hint}：{self.detail}" if self.detail else hint


class VoiceApp:
    """
    CC語音應用主類。

    職責：
    - 按正確順序初始化所有模組
    - 管理應用生命週期
    - 協調模組間的交互
    """

    # 錄音裝置不可用時的重試/通知節流間隔（秒）
    _RECORDER_RETRY_INTERVAL = 3.0
    _NO_MIC_HINT = "未偵測到麥克風，請接上裝置或在 Windows 聲音設定選擇輸入裝置"

    # ASR 子進程崩潰後的自動重啟策略（R5）
    _ASR_MAX_RESTARTS = 3
    _ASR_RESTART_COOLDOWN = 30.0  # 秒

    # LLM 從未配置時的引導提示：每個 session 只彈一次（U1）。
    # 內建免費 key 已停用，新用戶不設 key 就會每講一句被打斷一次。
    _llm_hint_shown: bool = False
    _LLM_NOT_CONFIGURED_HINT = (
        "尚未設定 LLM 服務商，本次已直接貼出識別原文。\n"
        "如需潤色請到 設定 → LLM 填入 API Key"
    )

    # 檔案轉譯逐段潤色：每段 1500 字、輸出等長，polish_timeout（預設 10s）
    # 唔夠用，但仍然必須有限 —— 無限等就係卡死。
    _FILE_POLISH_TIMEOUT_SCALE: float = 6.0

    # 逾時預算要跟輸入長度走。潤色輸出長度同輸入相當，而 compute_max_tokens()
    # 會為長輸入把 max_tokens 抬到 32768（即刻意支援「輸出一萬幾千字」），
    # 若同一次請求淨係俾 10 秒，長選取文字／長逐字稿必定逾時 —— 由「慢但成功」
    # 變成「永遠失敗」。同 compute_max_tokens 一樣：只往上調，永不低於設定值。
    _POLISH_SECONDS_PER_CHAR: float = 0.06   # 保守估 ~17 字/秒輸出
    _POLISH_TIMEOUT_MAX: float = 300.0       # 對齊 client 硬上限天花板
    # polish_timeout=0 舊註解寫「不限制」，但無限等就係本次要修的卡死。
    # 統一詮釋成「用設定頁上限」，唔再係真無限。
    _POLISH_TIMEOUT_UNLIMITED: float = 120.0

    # ─── 停滯上限 vs 總時長上限（2026-08-23）────────────────
    # polish_timeout 由「總時長」重新詮釋為「停滯容忍」：連續咁耐**冇任何
    # 輸出**先當佢死。原因：推理模型（DeepSeek-V4-Flash / V3.1-Terminus）
    # 思考階段只送 delta.reasoning_content，一個 content chunk 都冇，舊做法
    # 思考夠 10 秒就殺請求 —— 用戶撳右 Ctrl 重新潤色，等足 10 秒攞返未潤色
    # 原文，睇落就係「新角色冇生效」。詳見 llm/deadline.py。
    _POLISH_TOTAL_FACTOR: float = 6.0        # 總時長 = 停滯容忍 × 6
    _POLISH_STALL_MIN: float = 5.0           # 停滯容忍地板（防手改 config 設 1s）
    _POLISH_STALL_DEFAULT: float = 30.0      # polish_timeout=0／壞值時
    # socket read timeout 地板：唔可以直接攞潤色預算當 socket 死線 ——
    # 推理模型首字延遲隨時 >10s，實測連續 4 次 `Read timed out (read
    # timeout=10)`，用戶睇到「網路連線失敗」但網路根本冇事。
    _POLISH_MIN_READ_TIMEOUT: float = 30.0

    # 流程代號計數器（浮窗「中斷」用）。部分測試用 `VoiceApp.__new__` 建立實例、
    # 唔行 __init__，故保留 class 層預設值 0；正常實例由 __init__ 寫入同值
    # instance 層，兩者一齊運作。
    _flow_gen: int = 0
    _active_flow_gen: int = 0
    _is_recording_flow: bool = False
    _abort_event: threading.Event | None = None

    def __init__(self) -> None:
        self._config: AppConfig | None = None
        self._lifecycle = LifecycleManager()

        # Phase 2: ASR 核心
        self._recorder = None       # AudioRecorder
        # 錄音器初始化失敗原因（None = 正常）。無預設輸入裝置時 PortAudio 會拋
        # "Error querying device -1"，記下來供 UI 提示，避免按鍵時靜默無反應。
        self._recorder_error: str | None = None
        self._recorder_retry_time: float = 0.0
        self._asr_process = None    # ASRProcess
        # ASR 崩潰自動重啟的計數與節流（R5）
        self._asr_restart_attempts: int = 0
        self._asr_last_restart: float = 0.0
        self._text_processor = None # TextProcessor

        # Phase 3: 快捷鍵 + 輸出
        self._hotkey = None         # HotkeyListener（錄音）
        self._repolish_hotkey = None  # HotkeyListener（重新潤色，可選）
        self._polish_selection_hotkey = None  # HotkeyListener（潤色選取文字，可選）
        # 流程期間左鍵點選其他應用時更新貼上目標；單純切窗仍由 U9 守衛攔截。
        self._target_mouse_listener = None

        # Phase 4: 熱詞
        self._hotword = None        # HotwordManager

        # Phase 5: LLM
        self._llm = None            # LLMProcessor

        # Phase 6: GUI
        self._qt_app = None         # QApplication
        self._main_window = None    # MainWindow

        # Phase 7: 錄音歷史
        self._recording_db = None   # RecordingDatabase

        # 最後一次識別結果（用於複製）
        self._last_result: str = ""
        self._last_pre_llm_text: str = ""  # LLM 前文字（供重新潤色用）

        # 背景處理防重入（用 Lock 確保原子性，防止雙次觸發）。
        # _processing_lock 只保護下面兩個布林，臨界區必須是微秒級：
        # 錄音停止回調跑在 pynput 鉤子線程上，持鎖做 I/O 會讓全域快捷鍵失靈（R7）。
        self._is_processing: bool = False
        self._is_repolishing: bool = False
        self._is_recording_flow: bool = False
        self._processing_lock = threading.Lock()

        # U1：LLM 未配置的引導提示只彈一次；U14：降級提示只在服務商真的換了才彈
        self._llm_hint_shown: bool = False
        # U9：開口／觸發當下的目標視窗 handle，貼上前比對（0 = 未知，不檢查）
        self._target_hwnd: int = 0

        # 文件轉錄 single-flight guard
        # iter 3 Bug E：與 _is_processing 對稱，用 Lock 確保 check-and-set 原子性
        self._is_transcribing: bool = False
        self._transcribing_lock = threading.Lock()
        # 當前批次轉錄器；浮窗「中斷」會呼叫 cancel()，把取消一路傳到
        # FFmpeg 提取與 ASR 等待，而唔係只喺兩個檔案之間先察覺。
        self._active_transcriber = None

        # In-flight worker registry：shutdown 時要等這些 daemon thread 結束，
        # 避免資料庫寫入/剪貼板操作被中途打斷。
        self._active_workers: set[threading.Thread] = set()
        self._active_workers_lock = threading.Lock()

        # Shutdown guard：shutdown() 將其設為 True，後續 _spawn_worker 會拒絕
        # 新 worker 請求（避免 hotkey listener 尚未停止時新錄音進入導致 race）。
        self._is_shutting_down: bool = False

        # 流程代號計數器（浮窗「中斷」用）：每個流程開始攞一個新代號；中斷就
        # bump 代號，令所有 in-flight 截取咗舊代號嘅 worker 失效。用代號而唔係
        # 共用 cancel event，避免「中斷後又開始新錄音」令舊 worker 復活。
        self._flow_gen: int = 0
        # 當前語音流程（錄音中）所屬代號，供 _on_recording_stop 傳落 worker。
        self._active_flow_gen: int = 0
        # 中斷事件：只由 abort_current_flow 設定。語音／重新潤色／潤色選取用
        # `_flow_gen` 做取消判定（呢三條與錄音互斥，唔會誤取消）；但背景批次
        # 轉錄唔與錄音互斥，冇權用 `_flow_gen`（否則用戶一開新錄音就誤取消成
        # 批轉錄）——故轉錄改用呢個獨立事件，只有真「中斷」先 set。
        self._abort_event = threading.Event()

        # 伺服器模式：本機 OpenAI 兼容 ASR 接口（俾 Spokenly 調用）
        self._asr_server = None

    # ─── 公開屬性 ──────────────────────────────────────────

    @property
    def config(self) -> AppConfig:
        """當前配置（唯讀）。"""
        if self._config is None:
            raise RuntimeError("應用尚未初始化，配置不可用")
        return self._config

    @property
    def lifecycle(self) -> LifecycleManager:
        """生命週期管理器。"""
        return self._lifecycle

    def update_indicator_position(self, x: int, y: int) -> None:
        """浮窗被拖動 → 記錄自訂位置並儲存（不重啟任何服務）。

        拖動代表用戶明確指定位置，故同時關閉 indicator_auto_center，
        否則下次顯示又會跳回底部中央。
        """
        new_ui = replace(
            self._config.ui, indicator_x=x, indicator_y=y, indicator_auto_center=False,
        )
        self._config = replace(self._config, ui=new_ui)
        ConfigManager.save(self._config)
        logger.debug("指示器位置已更新: (%d, %d)", x, y)

    def reset_indicator_position(self, notify_gui: bool = True) -> None:
        """清除自訂位置 → 回到自動貼齊游標所在螢幕底部中央。

        Args:
            notify_gui: 是否命令浮窗即時歸位。浮窗自我修復那條路徑傳 False ——
                widget 早已自行歸位，重複下令只會多一次 queued move。
        """
        new_ui = replace(self._config.ui, indicator_auto_center=True)
        self._config = replace(self._config, ui=new_ui)
        ConfigManager.save(self._config)
        if notify_gui:
            self._invoke_gui("reset_recording_indicator")
        logger.info("指示器位置已重置為自動底部中央")

    # ─── 啟動與關閉 ────────────────────────────────────────

    def run(self) -> None:
        """啟動應用。"""
        try:
            self._initialize()
            self._print_banner()

            # 錄音器起不來時開機就提示，不用等使用者按半天快捷鍵才發現
            if not self._server_mode and (self._recorder is None or not self._recorder.is_open):
                self._invoke_gui("notify_warning", (str, self._NO_MIC_HINT))
                self._invoke_gui("set_status", (str, "未偵測到麥克風"))

            # 有 GUI 時進入 Qt 事件循環，否則用等待循環
            if self._qt_app is not None:
                logger.info("進入 Qt 事件循環")
                sys.exit(self._qt_app.exec())
            else:
                self._wait_loop()

        except SystemExit:
            pass
        except Exception as err:
            logger.error("應用運行異常: %s", err, exc_info=True)
            _show_crash_message(str(err))
        finally:
            self.shutdown()

    def shutdown(self) -> None:
        """關閉應用 — 觸發生命週期清理。"""
        # iter 3 Bug A：_is_shutting_down 設為 True 必須在 _active_workers_lock 內，
        # 確保與 _spawn_worker 的 atomic check 之間有 happens-before 關係。
        # 這保證：flag 寫入對任何後續拿鎖的 spawn 都可見，不會有 worker 跨過
        # shutdown 快照漏 join。
        with self._active_workers_lock:
            self._is_shutting_down = True
        self._lifecycle.request_shutdown(reason="應用退出")
        # 先等 in-flight daemon workers 結束（資料庫寫入、剪貼板貼上等），
        # 再讓 lifecycle 依序釋放 ASR / DB / GUI 等資源。
        self._wait_active_workers(timeout=5.0)
        self._lifecycle.cleanup()

    # ─── 初始化 ────────────────────────────────────────────

    def _initialize(self) -> None:
        """按順序初始化所有模組。"""
        # Phase 1: 基礎
        # setup_logging 必須先於 load()：否則配置損壞的 error log 發生在
        # handler 就緒之前，打包後既看不到 console 也不會落檔（R9）。
        setup_logging()
        # 上次被硬殺可能留下含明文 API Key 的 .config_*.tmp
        ConfigManager.cleanup_temp_files()
        self._config = ConfigManager.load()
        self._lifecycle.initialize()
        self._lifecycle.register_shutdown(self._on_shutdown_save_config)

        logger.info("CC語音 v%s 正在啟動...", self._config.version)

        if self._config.server.enabled:
            self._initialize_server_mode()
            return

        # Phase 2: 錄音 + ASR + 文字處理
        self._init_recorder()
        self._init_asr()
        self._init_text_processor()

        # Phase 3: 快捷鍵
        self._init_hotkey()
        self._init_repolish_hotkey()
        self._lifecycle.register_shutdown(self._stop_repolish_hotkey)
        self._init_polish_selection_hotkey()
        self._lifecycle.register_shutdown(self._stop_polish_selection_hotkey)
        self._init_target_window_tracker()

        # Phase 4: 熱詞
        self._init_hotword()

        # Phase 5: LLM
        self._init_llm()

        # Phase 6: 錄音歷史（GUI 之前，供 SettingsPanel 共享）
        self._init_recording_db()

        # Phase 7: GUI（最後初始化）
        self._init_gui()

    # ─── 伺服器模式 ────────────────────────────────────────

    @property
    def _server_mode(self) -> bool:
        return self._config is not None and self._config.server.enabled

    def _initialize_server_mode(self) -> None:
        """精簡初始化：只開 ASR + 文字處理 + 熱詞 + 托盤，唔開錄音／快捷鍵／LLM。"""
        logger.info("伺服器模式：只提供本機 ASR 接口")
        self._init_asr()
        self._init_text_processor()
        self._init_hotword()
        self._init_recording_db()   # 設定頁錄音歷史分頁需要
        self._init_gui()
        self._init_server()

    def _init_server(self) -> None:
        """啟動 OpenAI 兼容 HTTP 接口。失敗（例如 port 被佔）要讓用戶知道。"""
        from core.asr_server import ASRServer

        port = self._config.server.port
        try:
            self._asr_server = ASRServer(
                port=port, transcribe=self._server_transcribe,
                model_name=self._config.asr.model,
            )
            self._asr_server.start()
            self._lifecycle.register_shutdown(self._asr_server.stop)
            self._invoke_gui("set_status", (str, f"伺服器模式 :{port}"))
        except OSError as err:
            logger.error("ASR 伺服器啟動失敗（port %d）: %s", port, err)
            self._asr_server = None
            self._invoke_gui(
                "notify_warning", (str, f"⚠ 伺服器模式啟動失敗：port {port} 可能被佔用"),
            )

    def _server_transcribe(self, audio_bytes: bytes) -> str:
        """伺服器請求：ASR → 文字處理 → 熱詞。失敗拋 RuntimeError（回 HTTP 500）。"""
        duration = len(audio_bytes) / 4 / 16000
        if duration > self._config.audio.long_audio_threshold:
            outcome = self._recognize_long_audio(audio_bytes)
        else:
            outcome = self._try_recognize(audio_bytes)
        if not outcome.ok:
            raise RuntimeError(outcome.message)
        text = (outcome.text or "").strip()
        if not text:
            return ""
        if self._text_processor:
            text = self._text_processor.process(text)
        if self._hotword:
            text = self._hotword.correct(text)
        logger.info("伺服器識別 (%.1fs): %s", duration, text)
        return text

    def _restart_app(self) -> None:
        """啟動新進程（帶 --restart，會等本進程釋放單實例 mutex）後退出。"""
        import subprocess
        from utils.startup import _startup_argv

        cmd = _startup_argv() + ["--restart"]
        logger.info("模式切換，重新啟動: %s", cmd)
        try:
            subprocess.Popen(
                cmd, close_fds=True,
                creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP,
            )
        except OSError as err:
            logger.error("重新啟動失敗: %s", err)
            self._invoke_gui("notify_warning", (str, "⚠ 自動重啟失敗，請手動重開程式"))
            return
        if self._qt_app is not None:
            from PySide6.QtCore import QTimer
            QTimer.singleShot(0, self._qt_app.quit)

    def _init_recording_db(self) -> None:
        """初始化錄音歷史資料庫。"""
        try:
            from core.recording_db import RecordingDatabase
            self._recording_db = RecordingDatabase()
            self._lifecycle.register_shutdown(self._recording_db.close)
            logger.info("錄音歷史資料庫就緒")
        except Exception as err:
            logger.error("錄音歷史資料庫初始化失敗: %s", err, exc_info=True)

    def _init_recorder(self) -> None:
        """初始化（或重建）錄音模組。失敗時保留原因供 UI 提示（不可靜默）。

        重建前先回收舊錄音器：熱插拔多次時舊的 PortAudio stream 會一直佔著
        裝置，累積的 shutdown 回調也會愈積愈多。
        """
        self._close_recorder()
        try:
            import core.audio_recorder as ar_mod
            max_dur = float(self._config.audio.max_recording_seconds)
            recorder = ar_mod.AudioRecorder(max_duration=max_dur)
            recorder.set_limit_callback(self._on_recording_limit_reached)
            recorder.open()
            self._recorder = recorder
            self._recorder_error = None
            self._lifecycle.register_shutdown(self._close_recorder)
            logger.info("錄音模組就緒（上限 %.0f 秒）", max_dur)
        except Exception as err:
            self._recorder = None
            self._recorder_error = str(err)
            logger.error("錄音模組初始化失敗: %s", err)

    def _close_recorder(self) -> None:
        """關閉目前錄音器並解除其 shutdown 註冊（重建與關機共用）。"""
        recorder, self._recorder = self._recorder, None
        if recorder is None:
            return
        self._lifecycle.unregister_shutdown(self._close_recorder)
        try:
            recorder.close()
        except Exception as err:
            logger.warning("關閉舊錄音器失敗: %s", err)

    def _ensure_recorder(self) -> bool:
        """確保錄音器可用，不可用時嘗試重建。

        支援麥克風熱插拔：使用者插上麥克風或在系統設定選好輸入裝置後，
        下次按快捷鍵即可錄音，不需重啟程式。

        重試與通知都受 ``_RECORDER_RETRY_INTERVAL`` 節流：查詢音訊裝置會阻塞
        呼叫端（pynput 鍵盤線程），狂按快捷鍵時不可每次都 probe，托盤氣泡也
        不可刷屏。

        Returns:
            True 表示錄音器已就緒可錄音。
        """
        if self._recorder is not None and self._recorder.is_open:
            return True

        now = time.monotonic()
        if now - self._recorder_retry_time < self._RECORDER_RETRY_INTERVAL:
            return False
        self._recorder_retry_time = now

        self._init_recorder()
        if self._recorder is not None and self._recorder.is_open:
            logger.info("錄音裝置已恢復，錄音器重建成功")
            return True

        logger.warning("錄音裝置不可用: %s", self._recorder_error or "無預設輸入裝置")
        self._invoke_gui("notify_warning", (str, self._NO_MIC_HINT))
        return False

    def _on_recording_limit_reached(self) -> None:
        """錄音達到 max_recording_seconds 上限時的回調（在音頻線程中觸發）。

        - AudioRecorder 已將 _is_recording 設為 False，不會再追加新音頻
        - 透過 _invoke_gui 通知主線程更新浮窗狀態（會顯示「已達錄音上限」）
        - 主動 force_release()：不能假設快捷鍵一定還會送出 key-up（U6）。
          真的遺失時舊行為是這 30 分鐘音頻永不識別、永不入歷史。
        """
        logger.warning("錄音達到上限，自動停止追加")
        self._invoke_gui("set_status", (str, "已達錄音上限"))

        hotkey = getattr(self, "_hotkey", None)
        if hotkey is None:
            return

        def _release() -> None:
            try:
                hotkey.force_release()
            except Exception as err:
                logger.error("錄音上限強制釋放快捷鍵失敗: %s", err)

        # 本方法跑在 sounddevice 的音頻回調線程上，而 force_release 會一路
        # 走到 _on_recording_stop（30 分鐘音頻的 concatenate + spawn worker）。
        # 不能把音頻回調卡在那裡，丟到背景線程做。
        if self._spawn_worker(_release, name="hotkey-force-release") is None:
            _release()   # shutdown 中拒絕 spawn：寧可同步做，也不要丟掉錄音

    def _resolve_model_dir(self) -> Path:
        """根據配置中的模型 key 找到對應的模型目錄。"""
        from core.model_catalog import get_model_info

        model_key = self._config.asr.model
        info = get_model_info(model_key)
        if info is not None:
            return _MODELS_BASE / info.model_dir

        # 向後相容：若 key 不在目錄中，嘗試直接用 key 當子目錄名
        fallback = _MODELS_BASE / model_key
        if (
            fallback.resolve().is_relative_to(_MODELS_BASE.resolve())
            and fallback.exists()
        ):
            return fallback

        # 最終 fallback: 預設的 sensevoice
        return _MODELS_BASE / "sensevoice"

    def _init_asr(self) -> None:
        """初始化 ASR 子進程（載入模型）。"""
        model_dir = self._resolve_model_dir()

        # 嘗試從 model_catalog 取得文件名，否則用預設
        from core.model_catalog import get_model_info
        info = get_model_info(self._config.asr.model)
        model_filename = info.model_file if info else "model.onnx"
        tokens_filename = info.tokens_file if info else "tokens.txt"

        model_file = model_dir / model_filename
        tokens_file = model_dir / tokens_filename

        if not model_file.exists() or not tokens_file.exists():
            logger.warning(
                "配置的 ASR 模型不存在: %s，嘗試 fallback",
                self._config.asr.model,
            )
            # fallback: 掃描已安裝模型，用第一個可用的
            from core.model_catalog import get_installed_models
            installed = get_installed_models(_MODELS_BASE)
            if installed:
                info = installed[0]
                model_dir = _MODELS_BASE / info.model_dir
                model_file = model_dir / info.model_file
                tokens_file = model_dir / info.tokens_file
                logger.warning(
                    "自動切換到可用模型: %s (%s)",
                    info.name, info.key,
                )
            else:
                logger.warning(
                    "ASR 模型不存在: %s（需要 %s 和 %s）",
                    model_dir, model_filename, tokens_filename,
                )
                return

        try:
            from core.asr_process import ASRProcess

            model_name = info.name if info else self._config.asr.model
            logger.info("正在載入 ASR 模型 [%s]（首次約 10-30 秒）...", model_name)
            self._asr_process = ASRProcess(model_dir=model_dir, model_info=info)
            self._asr_process.start()
            self._lifecycle.register_shutdown(self._asr_process.stop)
            logger.info("ASR 子進程就緒，模型: %s", model_name)
        except Exception as err:
            logger.error("ASR 初始化失敗: %s", err, exc_info=True)
            self._asr_process = None

    def _init_text_processor(self) -> None:
        """初始化文字後處理。"""
        from core.text_processor import TextProcessor
        self._text_processor = TextProcessor(self._config.output)
        logger.info("文字處理模組就緒")

    def _init_hotkey(self) -> None:
        """初始化快捷鍵監聽。"""
        from utils.hotkey import HotkeyListener
        sc = self._config.shortcut

        self._hotkey = HotkeyListener(
            key=sc.key,
            threshold=sc.threshold,
            suppress=sc.suppress,
            on_activate=self._on_recording_start,
            on_deactivate=self._on_recording_stop,
        )
        self._hotkey.start()
        self._lifecycle.register_shutdown(self._hotkey.stop)

    def _make_repolish_hotkey(self, sc):
        """建立重新潤色 HotkeyListener（不自動 start）。"""
        from utils.hotkey import HotkeyListener

        if sc.repolish_instant:
            # 速發模式：鬆開時觸發
            return HotkeyListener(
                key=sc.repolish_key,
                threshold=0.05,  # 最小閾值防抖
                suppress=False,
                on_activate=None,
                on_deactivate=self._on_repolish_activate,
            )
        else:
            # 長按模式：長按觸發
            return HotkeyListener(
                key=sc.repolish_key,
                threshold=sc.threshold,
                suppress=False,
                on_activate=self._on_repolish_activate,
                on_deactivate=None,
            )

    def _init_repolish_hotkey(self) -> None:
        """初始化重新潤色快捷鍵（停用時直接返回）。"""
        if not self._config.shortcut.repolish_key:
            return
        self._repolish_hotkey = self._make_repolish_hotkey(self._config.shortcut)
        self._repolish_hotkey.start()
        logger.info("重新潤色快捷鍵已啟動: %s", self._config.shortcut.repolish_key)

    def _stop_repolish_hotkey(self) -> None:
        """停止重新潤色快捷鍵監聽（lifecycle 清理用）。"""
        if self._repolish_hotkey is not None:
            self._repolish_hotkey.stop()
            self._repolish_hotkey = None

    def _make_polish_selection_hotkey(self, sc):
        """建立潤色選取文字 HotkeyListener（不自動 start）。"""
        from utils.hotkey import HotkeyListener

        if sc.polish_selection_instant:
            # 速發模式：鬆開時觸發
            return HotkeyListener(
                key=sc.polish_selection_key,
                threshold=0.05,  # 最小閾值防抖
                suppress=False,
                on_activate=None,
                on_deactivate=self._on_polish_selection_activate,
            )
        else:
            # 長按模式：長按觸發
            return HotkeyListener(
                key=sc.polish_selection_key,
                threshold=sc.threshold,
                suppress=False,
                on_activate=self._on_polish_selection_activate,
                on_deactivate=None,
            )

    def _init_polish_selection_hotkey(self) -> None:
        """初始化潤色選取文字快捷鍵（停用時直接返回）。"""
        if not self._config.shortcut.polish_selection_key:
            return
        self._polish_selection_hotkey = self._make_polish_selection_hotkey(self._config.shortcut)
        self._polish_selection_hotkey.start()
        logger.info("潤色選取文字快捷鍵已啟動: %s", self._config.shortcut.polish_selection_key)

    def _stop_polish_selection_hotkey(self) -> None:
        """停止潤色選取文字快捷鍵監聽（lifecycle 清理用）。"""
        if self._polish_selection_hotkey is not None:
            self._polish_selection_hotkey.stop()
            self._polish_selection_hotkey = None

    def _init_target_window_tracker(self) -> None:
        """監聽流程期間的明確左鍵點選，允許用戶重新指定貼上視窗。"""
        try:
            from pynput import mouse

            def on_click(_x, _y, button, pressed) -> None:
                # WH_MOUSE_LL 在目標收到事件前回調；用 release 可確保 button-down
                # 已讓新視窗取得前景權，呢度讀到嘅先係用戶真正點選嘅視窗。
                if button == mouse.Button.left and not pressed:
                    self._retarget_after_click()

            self._target_mouse_listener = mouse.Listener(on_click=on_click)
            self._target_mouse_listener.start()
            self._lifecycle.register_shutdown(self._stop_target_window_tracker)
            logger.info("貼上目標點選追蹤已啟動")
        except Exception as err:  # noqa: BLE001 — 追蹤失敗仍保留原有安全比對
            self._target_mouse_listener = None
            logger.warning("無法啟動貼上目標點選追蹤: %s", err)

    def _stop_target_window_tracker(self) -> None:
        """停止貼上目標點選追蹤（lifecycle 清理用）。"""
        if self._target_mouse_listener is not None:
            self._target_mouse_listener.stop()
            self._target_mouse_listener = None

    def _retarget_after_click(self) -> None:
        """流程中點選其他應用 → 將該前景視窗設為新的明確貼上目標。"""
        with self._processing_lock:
            active = (
                self._is_recording_flow or self._is_processing or self._is_repolishing
            )
        if not active:
            return

        hwnd = self._capture_target_window()
        if not hwnd:
            return

        # 點浮窗「中斷」或拖動浮窗唔代表想把文字貼返州州自己；忽略本進程
        # 所有視窗，亦避免 WA_ShowWithoutActivating 在個別環境失效時污染目標。
        from utils.clipboard import window_process_id

        pid = window_process_id(hwnd)
        if not pid or pid == os.getpid():
            return
        previous = self._target_hwnd
        if hwnd != previous:
            self._target_hwnd = hwnd
            logger.info("用戶點選新貼上目標視窗: %s → %s", previous, hwnd)

    def _init_hotword(self) -> None:
        """初始化熱詞系統。"""
        if not self._config.hotword.enabled:
            logger.info("熱詞系統已停用")
            return

        try:
            from hotword.manager import HotwordManager
            self._hotword = HotwordManager(self._config.hotword)
            self._hotword.load_all()
            self._hotword.start_watcher()
            self._lifecycle.register_shutdown(self._hotword.stop_watcher)
            logger.info("熱詞系統就緒")
        except Exception as err:
            logger.error("熱詞系統初始化失敗: %s", err, exc_info=True)

    def _init_llm(self) -> None:
        """初始化 LLM 處理器。"""
        if not self._config.llm.enabled:
            logger.info("LLM 潤色已停用")
            return

        try:
            from llm.processor import LLMProcessor
            self._llm = LLMProcessor(self._config.llm)
            logger.info("LLM 處理器就緒")
        except Exception as err:
            logger.error("LLM 初始化失敗: %s", err, exc_info=True)

    def _init_gui(self) -> None:
        """初始化 PySide6 GUI。"""
        try:
            from PySide6.QtWidgets import QApplication
            from gui.main_window import MainWindow

            self._qt_app = QApplication.instance() or QApplication(sys.argv)
            self._main_window = MainWindow(app_controller=self)

            # 連接托盤信號
            tray = self._main_window._tray
            tray.quit_requested.connect(self._on_gui_quit)
            tray.copy_result_requested.connect(self._on_copy_result)
            tray.clear_memory_requested.connect(self._on_clear_memory)
            # settings_requested 由 MainWindow._on_settings 處理（切換到設定頁）
            tray.add_hotword_requested.connect(self._on_add_hotword)
            tray.add_rectify_requested.connect(self._on_add_rectify)
            tray.transcribe_requested.connect(self._on_transcribe_requested)
            tray.role_switch_requested.connect(self._on_role_switch)
            tray.startup_toggle_requested.connect(self._on_startup_toggle)
            tray.update_dialog_requested.connect(self._show_update_dialog)

            # 連接設定儲存信號：設定頁按「儲存」時套用新配置
            self._main_window.settings_save_requested.connect(self._apply_config)

            # 連接拖放信號
            self._main_window.files_dropped.connect(self._on_files_dropped)

            # 連接錄音歷史重新處理信號
            self._main_window.reprocess_requested.connect(self._on_history_reprocess)

            # 連接文件轉錄頁籤信號
            self._main_window._tab_transcribe.transcribe_requested.connect(self._on_files_dropped)

            # 初始化角色選單
            self._refresh_tray_roles()

            # 同步開機啟動狀態到托盤
            from utils.startup import is_startup_enabled
            tray.set_startup_checked(is_startup_enabled())

            # 不顯示主窗口（最小化到托盤）
            tray.show()
            tray.show_message("CC語音", (
                f"伺服器模式：http://127.0.0.1:{self._config.server.port}/v1"
                if self._server_mode else "已啟動，按住 CapsLock 說話"
            ))

            # 設定檔損壞已回退預設值 → 必須讓用戶知道，否則 API Key
            # 憑空消失卻毫無線索（R9）
            if ConfigManager.load_failed():
                backup = ConfigManager.quarantine_path()
                hint = "設定檔損壞，已重置為預設值"
                if backup:
                    hint += f"\n原檔已備份於：{backup}"
                self._invoke_gui("notify_warning", (str, hint))

            # 背景檢查是否有新版本
            self._init_updater()

            # 首次啟動：麥克風測試
            if not self._config.setup_complete and not self._server_mode:
                self._show_mic_test()

            self._lifecycle.register_shutdown(self._cleanup_gui)
            logger.info("GUI 就緒（托盤模式）")
        except ImportError as exc:
            logger.warning("GUI 模組載入失敗，以終端模式運行: %s", exc, exc_info=True)
        except Exception as err:
            logger.error("GUI 初始化失敗: %s", err, exc_info=True)

    def _init_updater(self) -> None:
        """啟動背景版本檢查。網路失敗時靜默忽略，不影響正常使用。"""
        try:
            from utils.updater import check_for_update
            from utils.paths import APP_VERSION

            def on_update_result(info) -> None:
                if info is None:
                    logger.debug("版本檢查未能完成（網路問題，已忽略）")
                    return
                if info.available:
                    logger.info(
                        "發現新版本: %s（目前: %s）",
                        info.remote_version,
                        APP_VERSION,
                    )
                    self._announce_update(info)
                else:
                    logger.debug("版本已是最新: %s", info.remote_version)

            check_for_update(on_update_result)
            logger.info("版本檢查線程已啟動")
        except Exception as err:
            logger.warning("版本檢查初始化失敗（已忽略）: %s", err)

    def _announce_update(self, info: object) -> None:
        """告知有新版本 —— 托盤入口 + 氣泡，不彈 modal（U19）。

        這是開機自啟的托盤常駐工具：用戶開機坐下就開始打字，modal 憑空
        跳出會搶走鍵盤焦點、吃掉正在輸入的字。要看詳情就點托盤那一項。
        """
        version = getattr(info, "remote_version", "")
        cfg = self._config
        if cfg is not None:
            if version and version == cfg.skipped_update_version:
                logger.info("版本 %s 已被使用者跳過，不再提示", version)
                return
            if time.time() < cfg.update_remind_after:
                logger.info("更新提示仍在「稍後提醒」期間，本次略過")
                return

        try:
            self._main_window._tray.show_update_available(info)
        except Exception as err:
            logger.warning("托盤更新入口顯示失敗: %s", err)

        self._invoke_gui(
            "notify_warning",
            (str, f"有新版本 v{version} 可用，右鍵托盤圖示 → 「有新版本」即可更新"),
        )

    def _apply_update_decision(self, decision: str, info: object) -> None:
        """把對話框的「跳過 / 稍後」寫回 config，否則下次開機又彈（U19）。"""
        if decision not in ("skip", "later") or self._config is None:
            return

        if decision == "skip":
            new_config = replace(
                self._config,
                skipped_update_version=getattr(info, "remote_version", ""),
            )
        else:
            new_config = replace(
                self._config, update_remind_after=time.time() + 24 * 3600,
            )

        self._config = new_config
        try:
            ConfigManager.save(new_config)
            logger.info("更新提示決定已記錄: %s", decision)
        except Exception as err:
            logger.error("寫入更新提示決定失敗: %s", err)

    def _show_update_dialog(self, info: object) -> None:
        """彈出更新對話框（僅由托盤入口觸發，不會自動彈出）。"""
        try:
            from gui.update_dialog import UpdateDialog
            dialog = UpdateDialog(info, parent=self._main_window)
            dialog.exec()
            self._apply_update_decision(dialog.decision, info)
        except Exception as err:
            logger.warning("更新對話框顯示失敗: %s", err)

    def _show_mic_test(self) -> None:
        """顯示麥克風測試對話框（首次啟動或手動觸發）。"""
        # 對話框內部直接呼叫 recorder，沒有 None guard：錄音器不可用時
        # 先提示再返回，避免點下去拋 AttributeError。
        if not self._ensure_recorder():
            self._invoke_gui("notify_warning", (str, self._NO_MIC_HINT))
            return
        try:
            import gui.mic_test_dialog as dlg_mod
            dlg = dlg_mod.MicTestDialog(self._recorder, self._asr_process, parent=None)
            dlg.exec()
            # 標記已完成首次設定
            if not self._config.setup_complete:
                self._config = replace(self._config, setup_complete=True)
                ConfigManager.save(self._config)
                logger.info("首次麥克風測試完成")
        except Exception as err:
            logger.warning("麥克風測試對話框失敗: %s", err, exc_info=True)

    # ─── 線程安全 GUI 更新 ────────────────────────────────

    def _invoke_gui(self, method: str, *args: tuple[type, object]) -> None:
        """從任意線程安全地調用 MainWindow 方法。

        Args:
            method: MainWindow 上的 slot 名稱
            *args: (type, value) 對，每對生成一個 Q_ARG
        """
        if not self._main_window:
            return
        from PySide6.QtCore import QMetaObject, Qt, Q_ARG
        q_args = [Q_ARG(t, v) for t, v in args]
        QMetaObject.invokeMethod(
            self._main_window, method,
            Qt.ConnectionType.QueuedConnection,
            *q_args,
        )

    def _invoke_flow_text(self, method: str, text: str, gen: int) -> None:
        """排入帶 generation 的 GUI 文字命令，由接收端丟棄舊流程更新。"""
        self._invoke_gui(method, (str, text), (int, gen))

    # ─── Worker registry（shutdown 時 join in-flight workers）────────

    def _spawn_worker(
        self, target, *, name: str = "worker", args: tuple = (),
    ) -> threading.Thread | None:
        """啟動 daemon worker thread 並加入 registry。

        Thread 執行結束時會自動從 registry 移除。
        shutdown 時 _wait_active_workers() 會 join 所有還活著的 workers。

        iter 3 Bug A 修復：atomic check-and-register —— 在同一把
        `_active_workers_lock` 內「檢查 _is_shutting_down + add registry」
        再 `thread.start()`。若 start 拋例外，rollback 時於 lock 內 discard。

        這消除了 iter 2 的 race window：start 後 register 前，shutdown 可
        snapshot 空 registry → worker 跑在已釋放資源上。

        行為：
        - shutdown 中（鎖內讀到 flag）：返回 None，不註冊、不 start
        - thread.start() 拋例外：在鎖內 discard 回滾，原例外上拋
        - 正常：register → start，返回 thread
        """
        def _runner():
            try:
                target(*args)
            finally:
                with self._active_workers_lock:
                    self._active_workers.discard(threading.current_thread())

        thread = threading.Thread(target=_runner, daemon=True, name=name)

        # Atomic: check flag + register 在同一把鎖內完成。
        # shutdown() 也必須在此鎖內設 _is_shutting_down=True，確保 happens-before。
        with self._active_workers_lock:
            if self._is_shutting_down:
                logger.warning("shutdown 中拒絕新 worker: %s", name)
                return None
            self._active_workers.add(thread)

        try:
            thread.start()
        except BaseException:
            # start 失敗 → 回滾 registry，讓呼叫端 finally reset flag
            with self._active_workers_lock:
                self._active_workers.discard(thread)
            raise
        return thread

    def _wait_active_workers(self, timeout: float = 5.0) -> None:
        """等待所有 in-flight workers 結束（最多 timeout 秒）。"""
        with self._active_workers_lock:
            workers = list(self._active_workers)
        if not workers:
            return
        logger.info("等待 %d 個背景 worker 結束（timeout=%.1fs）", len(workers), timeout)
        deadline = time.monotonic() + timeout
        for t in workers:
            remaining = max(0.0, deadline - time.monotonic())
            t.join(timeout=remaining)
            if t.is_alive():
                logger.warning("背景 worker 未在期限內結束: %s", t.name)

    # ─── 流程中斷（浮窗「中斷」按鈕）───────────────────────

    def _begin_flow(self) -> int:
        """開一個新流程並配一個新代號（每個流程獨立，唔會被上一個中斷影響）。

        每個頂層流程（新錄音／重新潤色／潤色選取）開頭攞一個代號，之後 worker
        一路帶住呢個代號；任何時候 `_flow_gen` 唔再等於佢，就代表流程已被
        中斷／被後續流程取代。

        `+=` 係 load-modify-store，喺 pynput 線程（_on_recording_start）同 GUI
        主線程（abort_current_flow）都可能執行，唔加鎖會丟失自增 → 兩流程攞同代號。
        用 _processing_lock 保護（此 lock 本已用於 `_is_processing` 等微秒臨界區）。
        """
        with self._processing_lock:
            self._flow_gen += 1
            return self._flow_gen

    def _flow_cancelled(self, gen: int) -> bool:
        """流程代號 gen 仲係唔係當前 active 代號。

        False = 仍係當前流程（未取消）；True = 已被中斷或取代。
        """
        return self._flow_gen != gen

    def _begin_recording_flow(self) -> int | None:
        """原子 claim 錄音流程與 generation，避免同重新潤色互相穿插。"""
        with self._processing_lock:
            if self._is_processing or self._is_repolishing or self._is_recording_flow:
                return None
            self._flow_gen += 1
            self._active_flow_gen = self._flow_gen
            self._is_recording_flow = True
            return self._flow_gen

    def abort_current_flow(self) -> None:
        """用戶喺浮窗撳「中斷」→ 取消所有進行中嘅流程並開啟設定頁。

        - bump 代號令所有 in-flight worker（語音／重新潤色／潤色選取）失效
        - set 獨立 `_abort_event` 令背景批次轉錄亦取消（轉錄唔與錄音互斥，
          故唔可以用 `_flow_gen`，否則一開新錄音就誤取消轉錄）
        - 若錄音中，直接 stop_recording（清空緩衝）；之後快捷鍵 release 再 stop
          只會得空 bytes → 早退，唔會 spawn worker
        - 唔用 force_release()：佢會觸發完整 _on_recording_stop 流水線，
          而中斷並唔想處理段音頻

        本方法由 GUI 主線程（浮窗按鈕 click）呼叫；stop_recording 有自己嘅 lock，
        唔會卡音頻線程。
        """
        with self._processing_lock:
            self._flow_gen += 1                     # 令所有 in-flight 流程失效
            self._is_processing = False
            self._is_repolishing = False
            self._is_recording_flow = False
        self._abort_event.set()                      # 令背景批次轉錄也取消
        with self._transcribing_lock:
            active_transcriber = self._active_transcriber
        if active_transcriber is not None:
            active_transcriber.cancel()
        if self._recorder is not None and self._recorder.is_recording:
            logger.info("浮窗中斷：停止錄音器")
            self._recorder.stop_recording()
        self._invoke_gui("abort_to_settings")

    # ─── 錄音回調 ──────────────────────────────────────────

    def _on_repolish_activate(self) -> None:
        """重新潤色快捷鍵觸發：在背景線程重新執行 LLM 潤色。"""
        if self._recorder is not None and self._recorder.is_recording:
            return
        if not self._last_result:
            return
        self._target_hwnd = self._capture_target_window()
        self._spawn_worker(self._run_repolish, name="repolish-worker")

    def _on_polish_selection_activate(self) -> None:
        """潤色選取文字快捷鍵觸發：在背景線程讀取選取文字並重新潤色。"""
        if self._recorder is not None and self._recorder.is_recording:
            return
        self._target_hwnd = self._capture_target_window()
        self._spawn_worker(self._run_polish_selection, name="polish-selection-worker")

    def _run_polish_selection(self) -> None:
        """背景線程：讀取當前選取文字、LLM 潤色、貼回覆蓋選取範圍。"""
        from utils.clipboard import ClipboardManager

        # single-flight：防止與錄音/重新潤色併發（不阻塞、不等待）
        gen = self._begin_exclusive()
        if gen is None:
            logger.info("已有處理進行中，忽略本次潤色選取文字")
            return
        final_status = "完成"
        try:
            selected = ClipboardManager.capture_selection()
            if not selected:
                final_status = ""  # 未偵測到選取文字：唔改動狀態列，淨係托盤氣泡通知
                self._invoke_flow_text("notify_flow_warning", "未偵測到選取文字", gen)
                return
            # 只記長度不記內容：選取文字來自使用者當下的剪貼板，可能是密碼
            # 或其他敏感資料，寫進 app.log 等同外洩（使用者常把 log 貼上 issue）
            logger.info("潤色選取文字開始: %d 個字元", len(selected))

            llm_processor, repolish_role = self._build_repolish_processor()
            if llm_processor is None:
                final_status = "未配置 LLM"
                self._invoke_flow_text("set_flow_status", final_status, gen)
                return
            if self._flow_cancelled(gen):
                final_status = ""
                return

            self._invoke_flow_text("set_flow_status", "LLM 處理中...", gen)
            result = self._try_llm_polish(
                selected,
                role_override=repolish_role,
                llm_processor=llm_processor,
                abort_gen=gen,
                **self._repolish_expectation(),
            )
            polished = result.text
            if self._flow_cancelled(gen):
                # 用戶撳「中斷」時 _try_llm_polish 會以 was_stopped 返回（error=
                # 「潤色逾時」），此處必須先認出「取消」而唔係當「逾時」——否則
                # 會彈「逾時」誤導提示，且 final_status 錯當「完成」。
                logger.info("潤色選取文字已取消（代號失效），唔貼出")
                final_status = ""
                return
            if result.error == "潤色逾時":
                # 逾時時 polished 就係原文，照樣 paste 會用純文字覆寫用戶原本
                # 嘅選取內容（格式、超連結、樣式全丟），零收益純破壞。
                # 其他失敗（API/網絡）維持既有「貼返原文、唔靜默中斷」行為。
                self._invoke_flow_text(
                    "notify_flow_warning", "⚠ 潤色選取文字逾時，已保留原本選取內容", gen,
                )
                return
            if not result.success:
                self._invoke_flow_text(
                    "notify_flow_warning", "⚠ 潤色選取文字失敗（請檢查網絡或 API Key）", gen,
                )

            logger.info("潤色選取文字結果: %d 個字元", len(polished))
            self._invoke_flow_text("append_flow_result", f"[潤色選取] {polished}", gen)
            self._invoke_flow_text(
                "append_flow_result", self._format_llm_run_line(result, repolish_role), gen,
            )

            if self._flow_cancelled(gen):
                logger.info("潤色選取文字已取消（代號失效），唔貼出")
                final_status = ""
                return

            restore = self._config.output.restore_clip if self._config else False
            if not ClipboardManager.paste_text(
                polished, restore=restore, expect_hwnd=self._target_hwnd,
            ):
                self._invoke_flow_text(
                    "notify_flow_warning",
                    "⚠ 未能自動貼上（視窗已切換或目標拒絕輸入）"
                    "，結果已喺剪貼板，可手動 Ctrl+V",
                    gen,
                )
        except Exception as err:
            logger.error("潤色選取文字異常: %s", err, exc_info=True)
            final_status = "失敗"
        finally:
            # 代號已失效（中斷）→ 獨佔權已由 abort_current_flow 釋放；若同時有
            # 新流程已 claim，呢度唔可以再 _end_exclusive()（否則破壞 single-flight）。
            if not self._flow_cancelled(gen):
                self._end_exclusive()
            if final_status and not self._flow_cancelled(gen):
                self._invoke_flow_text("set_flow_status", final_status, gen)

    def _repolish_expectation(self) -> dict:
        """重新潤色路徑預期用邊個服務商／模型（空 = 跟主設定）。"""
        if not self._config:
            return {}
        llm = self._config.llm
        return {
            "expect_provider": llm.repolish_provider or llm.active_provider,
            "expect_model": llm.repolish_model,
        }

    def _build_repolish_processor(self) -> tuple:
        """建立重新潤色用的 LLM 處理器和角色 ID。

        重新潤色係用戶主動撳快捷鍵觸發，唔受「LLM 潤色」總開關（llm.enabled）影響：
        LLMProcessor._is_ready() 會讀 config.enabled 並拒絕呼叫，所以凡係總開關
        關咗嘅路徑都必須用 dataclasses.replace(..., enabled=True) 顯式覆蓋，否則
        processor 建到都好，process() 一樣會即刻返「LLM 未就緒」、唔會真正打出去。
        """
        repolish_provider = self._config.llm.repolish_provider if self._config else ""
        repolish_model = self._config.llm.repolish_model if self._config else ""
        repolish_role = self._config.llm.repolish_role if self._config else ""

        if not repolish_provider:
            # 總開關開住且已有處理器 → 復用（保留連線池 / 對話歷史）。
            # 總開關關咗時 self._llm 未必係 None（session 內由開切關，
            # _apply_config 會把 enabled=False 灌入呢個共用物件）——但唔可以
            # 復用佢嚟繞過總開關，因為佢同主語音管線共用，改親會令正常錄音
            # 都跟住恢復潤色；呢種情況同 self._llm is None 一齊行 fallback。
            if self._config and self._llm is not None and self._config.llm.enabled:
                return self._llm, repolish_role
            return self._make_fallback_repolish_processor(), repolish_role

        try:
            from llm.processor import LLMProcessor

            temp_providers = dict(self._config.llm.providers)
            if repolish_provider in temp_providers:
                provider_dict = dict(temp_providers[repolish_provider])
                if repolish_model:
                    provider_dict["model"] = repolish_model
                temp_providers[repolish_provider] = provider_dict

            temp_llm_config = replace(
                self._config.llm,
                enabled=True,
                active_provider=repolish_provider,
                providers=temp_providers,
                # 重新潤色專用生成參數（同主服務商一模一樣，獨立可調）。
                # 揀咗獨立供應商先會用呢組值；「與主服務商相同」路徑（上面
                # repolish_provider 空）照用主參數。
                temperature=self._config.llm.repolish_temperature,
                max_tokens=self._config.llm.repolish_max_tokens,
                top_p=self._config.llm.repolish_top_p,
                frequency_penalty=self._config.llm.repolish_frequency_penalty,
                presence_penalty=self._config.llm.repolish_presence_penalty,
                do_sample=self._config.llm.repolish_do_sample,
                thinking_depth=self._config.llm.repolish_thinking_depth,
                extra_params_json=self._config.llm.repolish_extra_params_json,
            )
            processor = LLMProcessor(temp_llm_config)
            if not processor._is_ready():
                # 指定嘅 repolish_provider 唔存在/缺 API Key → 如實話畀用戶知，
                # 唔好靜默起一個打唔通嘅 processor 令流程扮成功。
                logger.warning("重新潤色指定服務商 '%s' 不可用（未配置或缺 API Key）", repolish_provider)
                return None, repolish_role
            logger.info("重新潤色使用服務商: %s, 模型: %s", repolish_provider, repolish_model or "預設")
            return processor, repolish_role
        except Exception as err:
            logger.error("建立重新潤色 LLM 處理器失敗: %s", err)
            # 用戶明確指定重新潤色服務商時，建立失敗唔可以靜默改送主服務商；
            # 供應商係資料去向／隱私邊界，必須明確失敗。
            return None, repolish_role

    def _make_fallback_repolish_processor(self) -> LLMProcessor | None:
        """self._llm 唔可用（總開關關咗，或未建立）時，即場建重新潤色專用處理器。

        沿用原本 active_provider + providers，但顯式 enabled=True 繞過總開關
        （唔改 self._config 本身，只係傳去 LLMProcessor 嘅臨時副本）。真係冇任何
        可用服務商（例如未填 API Key）時返 None，等 _run_repolish() 如實顯示
        「未配置 LLM」，唔好起一個唔會用嘅 processor 令流程靜默貼返原文扮成功。
        """
        if not self._config:
            return None

        from llm.provider import get_active_provider

        if get_active_provider(self._config.llm) is None:
            return None

        try:
            from llm.processor import LLMProcessor
            processor = LLMProcessor(replace(self._config.llm, enabled=True))
            logger.info(
                "LLM 總開關已關，重新潤色即場建立處理器（服務商: %s）",
                self._config.llm.active_provider or "無",
            )
            return processor
        except Exception as err:
            logger.error("即場建立重新潤色 LLM 處理器失敗: %s", err)
            return None

    def _begin_exclusive(self) -> int | None:
        """
        搶占「重新潤色 / 潤色選取文字」的獨佔權（single-flight）。

        持鎖區段只做布林檢查與設定（微秒級），LLM I/O 一律在鎖外進行 —— 否則
        會把阻塞等鎖的 pynput 鉤子線程卡住數十秒（R7）。

        Returns:
            True 表示搶到，呼叫者必須在 finally 呼叫 _end_exclusive()
        """
        with self._processing_lock:
            if self._is_processing or self._is_repolishing or self._is_recording_flow:
                return None
            self._is_repolishing = True
            self._flow_gen += 1
            return self._flow_gen

    def _abort_requested(self) -> bool:
        """Return whether the current cancellable batch operation was aborted."""
        return self._abort_event is not None and self._abort_event.is_set()

    def _end_exclusive(self) -> None:
        """釋放獨佔權（必須在 finally 呼叫）。"""
        with self._processing_lock:
            self._is_repolishing = False

    def _run_repolish(self) -> None:
        """背景線程：對 _last_result 重新執行 LLM 潤色並貼上。"""
        # single-flight：搶不到就直接放棄（不阻塞、不等待）
        gen = self._begin_exclusive()
        if gen is None:
            logger.info("已有處理進行中，忽略本次重新潤色")
            return
        final_status = "完成"
        try:
            source = self._last_pre_llm_text or self._last_result
            # 同 _run_polish_selection 一致：只記長度不記內容（密碼通常短於 60 字）
            logger.info("重新潤色開始: %d 個字元", len(source))
            logger.debug("重新潤色來源: %r", source[:60])

            llm_processor, repolish_role = self._build_repolish_processor()
            if llm_processor is None:
                final_status = "未配置 LLM"
                self._invoke_flow_text("set_flow_status", final_status, gen)
                return
            if self._flow_cancelled(gen):
                final_status = ""
                return

            self._invoke_flow_text("set_flow_status", "LLM 處理中...", gen)
            result = self._try_llm_polish(
                source,
                role_override=repolish_role,
                llm_processor=llm_processor,
                abort_gen=gen,
                **self._repolish_expectation(),
            )
            polished = result.text
            if self._flow_cancelled(gen):
                logger.info("重新潤色已取消（代號失效），唔貼出")
                final_status = ""
                return
            if result.not_configured:
                self._notify_llm_not_configured(gen)
            elif not result.success:
                self._invoke_flow_text(
                    "notify_flow_warning", "⚠ 重新潤色失敗（請檢查網絡或 API Key）", gen,
                )
            with self._processing_lock:
                if self._flow_gen != gen:
                    final_status = ""
                    return
                self._last_result = polished

            logger.info("重新潤色結果: %s", polished)
            self._invoke_flow_text("append_flow_result", f"[重新潤色] {polished}", gen)
            self._invoke_flow_text(
                "append_flow_result", self._format_llm_run_line(result, repolish_role), gen,
            )

            if self._flow_cancelled(gen):
                logger.info("重新潤色已取消（貼上前），唔貼出")
                final_status = ""
                return

            if self._config and self._config.output.paste_mode:
                from utils.clipboard import ClipboardManager
                if not ClipboardManager.paste_text(
                    polished,
                    restore=self._config.output.restore_clip,
                    expect_hwnd=self._target_hwnd,
                ):
                    self._invoke_flow_text(
                        "notify_flow_warning",
                        "⚠ 未能自動貼上（視窗已切換或目標拒絕輸入）"
                        "，結果已喺剪貼板，可手動 Ctrl+V",
                        gen,
                    )
        except Exception as err:
            logger.error("重新潤色異常: %s", err, exc_info=True)
            final_status = "失敗"
        finally:
            # 代號已失效（中斷）→ 獨佔權已由 abort_current_flow 釋放；若同時有
            # 新流程已 claim，呢度唔可以再 _end_exclusive()（否則破壞 single-flight）。
            if not self._flow_cancelled(gen):
                self._end_exclusive()
            if final_status and not self._flow_cancelled(gen):
                self._invoke_flow_text("set_flow_status", final_status, gen)

    def _on_history_reprocess(self, record_id: int, role_id: str) -> None:
        """錄音歷史重新處理：在背景線程對指定記錄重新執行 LLM 潤色。"""
        self._spawn_worker(
            self._run_history_reprocess,
            args=(record_id, role_id),
            name="history-reprocess",
        )

    def _run_history_reprocess(self, record_id: int, role_id: str) -> None:
        """背景線程：重新處理錄音歷史記錄。"""
        try:
            record = self._recording_db.get_by_id(record_id)
            if record is None:
                logger.warning("重新處理失敗: 找不到記錄 id=%d", record_id)
                return

            source = record.asr_text
            if not source:
                logger.warning("重新處理失敗: 記錄 id=%d 無 ASR 文字", record_id)
                return

            if not role_id:
                # 僅 ASR，清除 LLM 結果
                self._recording_db.update(record_id, llm_text="", role_id="")
                logger.info("重新處理(僅ASR): id=%d", record_id)
            else:
                result = self._try_llm_polish(source, role_override=role_id)
                # Bug 5 修復：只有成功處理才更新歷史記錄
                # 錯誤情況（API 失敗、超時）不覆蓋原有結果
                if result.success:
                    self._recording_db.update(
                        record_id, llm_text=result.text, role_id=role_id,
                    )
                    logger.info("重新處理完成: id=%d, role=%s", record_id, role_id)
                elif result.was_processed and result.error:
                    # LLM 處理失敗，保留原有記錄
                    logger.warning("重新處理失敗: id=%d, 錯誤: %s", record_id, result.error)
                else:
                    logger.info("重新處理跳過: id=%d, 無 LLM 可用", record_id)

            # 刷新歷史列表
            self._invoke_gui("refresh_history")
        except Exception as err:
            logger.error("重新處理異常: %s", err, exc_info=True)

    def _on_recording_start(self) -> None:
        """快捷鍵長按觸發：開始錄音。

        錄音器不可用時給出明確 UI 反饋（狀態列 + 托盤氣泡），
        不可靜默 return——否則使用者只會看到「按了沒反應」。

        上一段仍在處理時直接拒絕開錄（U5）：舊行為是照常收音、狀態列寫
        「錄音中...」，鬆手才靜默丟棄 —— 用戶整段話白講，還會誤以為是
        識別錯誤。第一時間講清楚，他就不用開口。
        """
        with self._processing_lock:
            busy = self._is_processing or self._is_repolishing or self._is_recording_flow
        if busy:
            logger.info("上一段仍在處理中，拒絕開始新錄音")
            self._invoke_gui("set_status", (str, "上一段處理中"))
            self._invoke_gui(
                "notify_warning", (str, "⚠ 上一段仍在處理中，請稍候再說"),
            )
            return

        if not self._ensure_recorder():
            self._invoke_gui("set_status", (str, "未偵測到麥克風"))
            return

        # 記下開口當下的目標視窗：潤色管線可耗 10-30 秒，貼上前要確認
        # 用戶沒有切走（U9）
        self._target_hwnd = self._capture_target_window()

        # 開新流程代號：中斷／新錄音都會令上一代號失效
        gen = self._begin_recording_flow()
        if gen is None:
            logger.info("準備錄音期間另一流程已取得執行權，取消本次錄音")
            self._invoke_gui("set_status", (str, "上一段處理中"))
            return

        try:
            self._recorder.start_recording()
        except Exception:
            with self._processing_lock:
                if self._flow_gen == gen:
                    self._is_recording_flow = False
            raise
        if self._flow_cancelled(gen):
            if self._recorder.is_recording:
                self._recorder.stop_recording()
            logger.info("錄音啟動期間流程已取消，已立即停止")
            return
        logger.info("錄音開始")
        self._invoke_flow_text("set_flow_status", "錄音中...", gen)

    def _on_recording_stop(self) -> None:
        """快捷鍵鬆開觸發：停止錄音，交給背景線程處理。

        pynput 線程只做 stop_recording（非常快），其餘全部
        移到背景 daemon thread，避免阻塞快捷鍵監聽和 UI。

        Atomic guard：檢查 _is_processing 與設為 True 必須在同一把鎖下完成，
        否則兩次快速 release 會同時通過檢查並各 spawn 一個 worker。
        """
        if self._recorder is None:
            return

        gen = self._active_flow_gen
        audio_bytes = self._recorder.stop_recording()
        duration = len(audio_bytes) / 4 / 16000  # float32 = 4 bytes

        if duration < 0.1:
            with self._processing_lock:
                current = self._flow_gen == gen
                if current:
                    self._is_recording_flow = False
            logger.debug("錄音太短（%.2f 秒），已忽略", duration)
            if current:
                self._invoke_flow_text("set_flow_status", "就緒", gen)
            return

        # Atomic check-and-set：同一把鎖內完成「guard 檢查 + 搶占」。
        # 本方法跑在 pynput listener thread（擁有 WH_KEYBOARD_LL 鉤子那條），
        # 所以這段臨界區必須是微秒級 —— 任何 I/O 都不得在持鎖時進行（R7）。
        with self._processing_lock:
            if self._flow_gen != gen:
                stale = True
                busy = False
            elif self._is_processing or self._is_repolishing:
                stale = False
                busy = True
            else:
                stale = False
                busy = False
                self._is_recording_flow = False
                self._is_processing = True
        if stale:
            logger.info("停止錄音期間流程已取消，丟棄舊音頻")
            return
        if busy:
            # _on_recording_start 已擋在前面，走到這裡代表競態。仍要出聲：
            # 靜默丟棄 = 用戶白講一整段還不知道（U5）
            logger.warning("上一次處理還在進行中，本段錄音已丟棄")
            self._invoke_gui("set_status", (str, "上一段處理中"))
            self._invoke_gui(
                "notify_warning",
                (str, "⚠ 上一段仍在處理中，本次錄音未送出，請重講"),
            )
            return

        logger.info("錄音完成: %.1f 秒, %d bytes", duration, len(audio_bytes))

        # 在背景線程中處理 ASR + 文字處理 + 熱詞 + LLM + 輸出。
        # spawn 失敗（shutdown 中或 thread.start 例外）必須 reset _is_processing，
        # 否則下次錄音被誤判為「仍在處理」永久卡住。
        # 喺 spawn 當刻截取 gen（而唔係 worker 之後惰性讀取）：若 worker 未跑，
        # 用戶已中斷＋開始新錄音，惰性讀取會攞到新代號、誤舊音頻當現行流程處理
        # （見 design comment：代號只會單調遞增，唔會翻生）。
        try:
            worker = self._spawn_worker(
                lambda: self._process_audio(audio_bytes, gen=gen),
                name="voice-worker",
            )
            if worker is None:
                # shutdown 拒絕：reset flag 避免下次判重阻塞
                with self._processing_lock:
                    self._is_processing = False
        except BaseException:
            with self._processing_lock:
                self._is_processing = False
            raise

    def _process_audio(self, audio_bytes: bytes, gen: int | None = None) -> None:
        """背景線程：完整的語音處理流水線。

        ASR 辨識 → 文字後處理 → 熱詞校正 → 過濾噪音 → LLM 潤色 → 輸出。
        所有 GUI 更新透過 _invoke_gui() 回到主線程。
        每個環節記錄耗時和中間結果，方便診斷。

        gen 係開錄音時配嘅流程代號：`_flow_cancelled(gen)` 一變 True（用戶喺
        浮窗撳「中斷」／已開新錄音）就即刻早退，唔貼低可能屬於上一段嘅原文。
        gen 為 None 時用 `self._active_flow_gen`（正常由 _on_recording_start 配）。

        注意：_is_processing 在 _on_recording_stop 已 atomic 設為 True，
        本方法只負責在 finally 重置回 False。
        """
        if gen is None:
            gen = self._active_flow_gen
        timings: dict[str, float] = {}
        rec_duration = len(audio_bytes) / 4 / 16000  # float32 = 4 bytes
        # 終結狀態：成功 → "完成"、失敗 → "失敗"、空結果/過濾 → "就緒"
        final_status = "就緒"

        try:
            if self._flow_cancelled(gen):
                logger.info("語音處理已取消（代號失效），跳過")
                return

            pipeline_start = time.monotonic()
            self._invoke_flow_text("set_flow_status", "識別中...", gen)

            # ── 1. ASR 識別（短音頻一次性 / 長音頻分段）─────
            t = time.monotonic()
            long_threshold = self._config.audio.long_audio_threshold
            if rec_duration > long_threshold:
                logger.info(
                    "長音頻 %.1fs > %.0fs，啟用分段識別",
                    rec_duration, long_threshold,
                )
                outcome = self._recognize_long_audio(audio_bytes, abort_gen=gen)
            else:
                outcome = self._try_recognize(audio_bytes, abort_gen=gen)
            timings["ASR"] = time.monotonic() - t

            if self._flow_cancelled(gen):
                logger.info("語音處理已取消（ASR 後），跳過")
                return

            # ASR 不可用 → 必須讓使用者看見，否則核心功能整個死掉但
            # 狀態列仍顯示「就緒」，使用者只會反覆重講（R4）
            if not outcome.ok:
                with self._processing_lock:
                    if self._flow_gen != gen:
                        return
                    self._last_result = ""
                    self._last_pre_llm_text = ""
                self._invoke_flow_text("notify_flow_warning", outcome.message, gen)
                self._invoke_flow_text("append_flow_result", outcome.message, gen)
                self._print_timings(rec_duration, timings, final_text=None)
                final_status = "失敗"
                return

            text = outcome.text
            if not text or not text.strip():
                with self._processing_lock:
                    if self._flow_gen != gen:
                        return
                    self._last_result = ""
                    self._last_pre_llm_text = ""
                self._print_timings(rec_duration, timings, final_text=None)
                return

            asr_raw_text = text  # 保存 ASR 原始結果
            logger.info("ASR 原始結果: %s", text)

            # ── 2. 文字後處理 ───────────────────────────────
            t = time.monotonic()
            self._invoke_flow_text("set_flow_status", "處理中...", gen)
            if self._text_processor:
                text = self._text_processor.process(text)
            timings["文字處理"] = time.monotonic() - t
            logger.debug("文字處理後: %s", text)

            # ── 3. 熱詞替換 ────────────────────────────────
            t = time.monotonic()
            self._invoke_flow_text("set_flow_status", "校正中...", gen)
            if self._hotword:
                text = self._hotword.correct(text)
            timings["熱詞"] = time.monotonic() - t
            logger.debug("熱詞校正後: %s", text)

            # ── 4. 過濾純標點 / 無實質內容 ──────────────────
            _NOISE_CHARS = "。，、！？.!?,;：:… \t\n"
            if not text.strip(_NOISE_CHARS):
                logger.debug("過濾純標點 ASR 結果: %r", text)
                with self._processing_lock:
                    if self._flow_gen != gen:
                        return
                    self._last_result = ""
                    self._last_pre_llm_text = ""
                self._print_timings(rec_duration, timings, final_text=None)
                return

            # ── 5. LLM 潤色（可選，短文本跳過）──────────────
            if self._flow_cancelled(gen):
                logger.info("語音處理已取消（潤色前），跳過")
                return

            min_chars = self._config.llm.min_polish_chars if self._config else LLMConfig().min_polish_chars
            skip_llm = len(text.strip()) < min_chars
            if skip_llm:
                logger.debug("短文本跳過 LLM: %r (%d 字符，門檻 %d)", text, len(text.strip()), min_chars)

            with self._processing_lock:
                if self._flow_gen != gen:
                    return
                self._last_pre_llm_text = text

            t = time.monotonic()
            if self._config and self._config.llm.enabled and not skip_llm:
                self._invoke_flow_text("set_flow_status", "潤色中...", gen)
                result = self._try_llm_polish(text, abort_gen=gen)
                text = result.text
                timings["LLM"] = time.monotonic() - t
                if self._flow_cancelled(gen):
                    # 中斷後唔好彈「潤色逾時」誤導 —— 直接早退
                    logger.info("語音處理已取消（潤色後），跳過")
                    return
                if result.success:
                    if timings["LLM"] > 0.01:
                        logger.info("LLM 潤色後: %s", text)
                elif result.not_configured:
                    # 「還沒設定」不是失敗：整個 session 只提示一次（U1）
                    self._notify_llm_not_configured(gen)
                elif result.error == "潤色逾時":
                    # 逾時 → 貼原文 + 專屬提示（逾時後 result.text 就係原文，
                    # 所以用 text 重算出嚟嘅預算同實際用嗰個一致）
                    _to = int(self._polish_stall_for())
                    self._invoke_flow_text(
                        "notify_flow_warning", f"⚠ 潤色逾時（連續 {_to}s 冇回應），已貼原文", gen,
                    )
                else:
                    # A2：潤色失敗唔好靜默 —— 貼出嘅係未潤色原文，彈托盤通知俾用戶知
                    logger.warning("LLM 潤色失敗，貼出未潤色原文（error=%s）", result.error)
                    self._invoke_flow_text(
                        "notify_flow_warning", "⚠ 潤色失敗，已貼原文（請檢查網絡或 API Key）", gen,
                    )
            else:
                timings["LLM"] = 0.0  # 未調用 LLM

            # ── 計算總耗時 ──────────────────────────────────
            timings["總計"] = time.monotonic() - pipeline_start

            with self._processing_lock:
                if self._flow_gen != gen:
                    logger.info("語音處理已取消（提交結果前），跳過")
                    return
                self._last_result = text
            logger.info("輸出: %s", text)

            # 輸出計時摘要（Console + GUI）
            self._print_timings(rec_duration, timings, final_text=text)

            # 更新 GUI：結果 + 計時 + 模型/角色資訊
            self._invoke_flow_text("append_flow_result", text, gen)
            timing_line = self._format_timing_line(rec_duration, timings)
            self._invoke_flow_text("append_flow_result", timing_line, gen)

            # 顯示模型和角色資訊
            model_info_line = self._get_model_role_info()
            if model_info_line:
                self._invoke_flow_text("append_flow_result", model_info_line, gen)

            # ── 6. 儲存錄音歷史（記錄優先：先落庫，再做輸出）──────────
            #   置於剪貼板輸出之前，確保即使貼上/GUI 環節出錯，記錄都唔會遺失。
            if (
                self._recording_db
                and self._config
                and self._config.history.enabled
                and rec_duration >= self._config.history.min_duration
            ):
                try:
                    with self._processing_lock:
                        if self._flow_gen != gen:
                            logger.info("語音處理已取消（寫入歷史前），跳過")
                            return
                        llm_text = text if self._config.llm.enabled else ""
                        role_id = self._config.llm.active_role if self._config.llm.enabled else ""
                        model_key = self._config.asr.model
                        recording_db = self._recording_db
                    record_id = recording_db.insert(
                        audio_bytes=audio_bytes,
                        duration=rec_duration,
                        asr_text=asr_raw_text,
                        llm_text=llm_text,
                        role_id=role_id,
                        model_key=model_key,
                    )
                    if self._flow_cancelled(gen):
                        recording_db.delete(record_id)
                        logger.info("語音處理寫入歷史期間被取消，已移除記錄 id=%d", record_id)
                        return
                    self._invoke_gui("refresh_flow_history", (int, gen))
                except Exception as db_err:
                    logger.warning("儲存錄音歷史失敗: %s", db_err)

            # ── 7. 透過剪貼板粘貼（輸出，置於記錄之後）──────────────
            if self._flow_cancelled(gen):
                # 中斷後唔貼低呢段（可能係上一段被取代嘅音頻）
                logger.info("語音處理已取消（貼上前），唔貼出結果")
                return

            if self._config and self._config.output.paste_mode:
                from utils.clipboard import ClipboardManager
                if not ClipboardManager.paste_text(
                    text,
                    restore=self._config.output.restore_clip,
                    expect_hwnd=self._target_hwnd,
                ):
                    self._invoke_flow_text(
                        "notify_flow_warning",
                        "⚠ 未能自動貼上（視窗已切換或目標拒絕輸入）"
                        "，結果已喺剪貼板，可手動 Ctrl+V",
                        gen,
                    )

            # 流水線完整走到底且 text 非空 → 明確成功
            final_status = "完成"

        except Exception as err:
            logger.error("語音處理異常: %s", err, exc_info=True)
            final_status = "失敗"
        finally:
            with self._processing_lock:
                # 代號已失效（中斷）→ 旗標已由 abort_current_flow 清走；若同時
                # 有新流程已 claim，呢度唔可以再 reset（否則破壞 single-flight）。
                if not self._flow_cancelled(gen):
                    self._is_processing = False
            # 舊 worker 已被中斷／取代時唔可以再排「就緒」覆蓋新流程狀態。
            if not self._flow_cancelled(gen):
                self._invoke_flow_text("set_flow_status", final_status, gen)

    # ─── 計時工具 ──────────────────────────────────────────

    def _get_model_role_info(self) -> str:
        """取得當前 ASR 模型和 LLM 角色的顯示名稱。"""
        from core.model_catalog import get_model_info
        from llm.roles import resolve_role

        # 獲取模型名稱
        model_key = self._config.asr.model if self._config else ""
        model_info = get_model_info(model_key)
        model_name = model_info.name if model_info else model_key

        # 獲取角色名稱
        if self._config and self._config.llm.enabled:
            role_key = self._config.llm.active_role
            role_config = resolve_role(
                role_key,
                custom_roles=self._config.llm.custom_roles,
                builtin_overrides=self._config.llm.builtin_overrides,
            )
            role_name = role_config.name
        else:
            role_name = "無"

        from llm.provider import get_active_provider
        provider = get_active_provider(self._config.llm) if self._config and self._config.llm.enabled else None
        llm_part = f" | LLM: {provider.model}" if provider else ""

        return f"[模型: {model_name} | 角色: {role_name}{llm_part}]"

    @staticmethod
    def _format_timing_line(
        rec_duration: float,
        timings: dict[str, float],
    ) -> str:
        """格式化一行計時摘要。"""
        parts = [f"錄音 {rec_duration:.1f}s"]
        for name, elapsed in timings.items():
            parts.append(f"{name} {elapsed:.2f}s")
        return "[計時] " + " | ".join(parts)

    def _print_timings(
        self,
        rec_duration: float,
        timings: dict[str, float],
        final_text: str | None,
    ) -> None:
        """將計時摘要印到 Console 和日誌。"""
        line = self._format_timing_line(rec_duration, timings)
        logger.info(
            "語音處理計時: %s (結果=%s)",
            line,
            repr(final_text[:50]) if final_text else "無",
        )

    def _ensure_asr(self) -> bool:
        """
        確保 ASR 子進程可用；已死則嘗試重啟（比照 _ensure_recorder 熱插拔）。

        子進程崩潰後原本永遠不會重啟，語音輸入永久失效直到使用者自己
        重開程式，而托盤圖示照常亮著（R5）。

        注意：restart() 內部阻塞最長 120 秒，只能在 worker 線程呼叫。

        Returns:
            True 表示可用（或重啟成功）
        """
        if self._asr_process is None:
            return False
        if self._asr_process.is_running:
            self._asr_restart_attempts = 0
            return True

        if self._asr_restart_attempts >= self._ASR_MAX_RESTARTS:
            logger.error("ASR 重啟已達上限 %d 次，不再嘗試", self._ASR_MAX_RESTARTS)
            return False

        elapsed = time.monotonic() - self._asr_last_restart
        if elapsed < self._ASR_RESTART_COOLDOWN:
            logger.warning("ASR 重啟節流中（距上次 %.0fs）", elapsed)
            return False

        self._asr_restart_attempts += 1
        self._asr_last_restart = time.monotonic()
        logger.warning("ASR 子進程已停止，嘗試重啟（第 %d 次）", self._asr_restart_attempts)
        self._invoke_gui("set_status", (str, "語音模型重啟中..."))

        try:
            self._asr_process.restart()
        except Exception as err:
            logger.error("ASR 重啟失敗: %s", err, exc_info=True)
            self._invoke_gui("notify_warning", (str, f"⚠ 語音模型重啟失敗：{err}"))
            return False

        logger.info("ASR 子進程重啟成功")
        self._asr_restart_attempts = 0
        return True

    def _try_recognize(
        self, audio_bytes: bytes, abort_gen: int | None = None,
    ) -> AsrOutcome:
        """
        發送音頻到 ASR 子進程進行識別。

        回傳 AsrOutcome 而非 Optional[str]：呼叫端要能區分「識別到空白」
        （使用者沒出聲）與「識別不可用」（真的壞了），否則失敗會被靜默
        吞掉，狀態列還顯示「就緒」（R4）。
        """
        if not self._ensure_asr():
            logger.warning("ASR 未就緒，語音識別不可用")
            return AsrOutcome(failure=AsrFailure.NOT_READY)

        try:
            from core.asr_process import ASRRequest, new_task_id

            request = ASRRequest(
                task_id=new_task_id(),
                audio_data=audio_bytes,
                sample_rate=16000,
                is_final=True,
            )

            duration = len(audio_bytes) / 4 / 16000
            timeout = max(30.0, duration * 1.5)
            logger.info("識別中... (%.0f秒音頻, 超時%.0f秒)", duration, timeout)
            response = self._asr_process.send_and_wait(
                request,
                timeout=timeout,
                should_cancel=(
                    (lambda: self._flow_cancelled(abort_gen))
                    if abort_gen is not None else None
                ),
            )

            if response.error:
                logger.error("ASR 識別錯誤: %s", response.error)
                return AsrOutcome(failure=AsrFailure.ERROR, detail=response.error)

            if not response.text:
                logger.info("未識別到語音內容")
                return AsrOutcome(text="")

            logger.info("ASR 識別: %s", response.text)
            return AsrOutcome(text=response.text)

        except InterruptedError:
            logger.info("ASR 識別已取消")
            return AsrOutcome(text="")
        except TimeoutError:
            logger.error("ASR 識別超時")
            return AsrOutcome(failure=AsrFailure.TIMEOUT)
        except Exception as err:
            logger.error("ASR 識別異常: %s", err, exc_info=True)
            return AsrOutcome(failure=AsrFailure.ERROR, detail=str(err))

    def _recognize_long_audio(
        self, audio_bytes: bytes, abort_gen: int | None = None,
    ) -> AsrOutcome:
        """長音頻分段識別 → 文字拼接。

        將 float32 PCM 按 audio.segment_seconds 切片，串行送 ASR 子進程，
        每段識別後拼接結果。每段內部呼叫 _try_recognize() 重用既有重試/超時邏輯。

        Args:
            audio_bytes: float32 PCM bytes（16kHz 單聲道）

        Returns:
            AsrOutcome；任一段失敗仍嘗試後續段，全部失敗則帶回最後一個失敗原因
        """
        if not self._ensure_asr():
            logger.warning("ASR 未就緒，無法分段識別")
            return AsrOutcome(failure=AsrFailure.NOT_READY)

        import numpy as np

        audio_cfg = self._config.audio
        sample_rate = 16000
        # 保底檢查：AudioConfig.__post_init__ 已 clamp，但額外防禦以防未來回歸
        seg_seconds = max(1.0, float(audio_cfg.segment_seconds))
        overlap_seconds = max(0.0, float(audio_cfg.segment_overlap))
        if overlap_seconds >= seg_seconds:
            overlap_seconds = max(0.0, seg_seconds - 0.1)
        seg_samples = int(seg_seconds * sample_rate)
        overlap_samples = int(overlap_seconds * sample_rate)
        stride = max(1, seg_samples - overlap_samples)

        # float32 → numpy 陣列（4 bytes/sample）
        audio_arr = np.frombuffer(audio_bytes, dtype=np.float32)
        total_samples = len(audio_arr)

        # 切片計算
        slices: list[tuple[int, int]] = []
        pos = 0
        while pos < total_samples:
            end = min(pos + seg_samples, total_samples)
            slices.append((pos, end))
            if end >= total_samples:
                break
            pos += stride

        total_segs = len(slices)
        logger.info(
            "分段識別: 總長 %.1fs → %d 段（每段 %.0fs，重疊 %.1fs）",
            total_samples / sample_rate,
            total_segs,
            audio_cfg.segment_seconds,
            audio_cfg.segment_overlap,
        )

        parts: list[str] = []
        last_failure: Optional[AsrOutcome] = None
        for idx, (start, end) in enumerate(slices, 1):
            if abort_gen is not None and self._flow_cancelled(abort_gen):
                logger.info("長音頻分段識別已取消")
                return AsrOutcome(text="")
            status = f"分段識別中 ({idx}/{total_segs})..."
            if abort_gen is None:
                self._invoke_gui("set_status", (str, status))
            else:
                self._invoke_flow_text("set_flow_status", status, abort_gen)
            seg_arr = audio_arr[start:end]
            seg_bytes = seg_arr.tobytes()  # 已是 float32，無需轉型
            seg_outcome = self._try_recognize(seg_bytes, abort_gen=abort_gen)
            if not seg_outcome.ok:
                last_failure = seg_outcome
                logger.warning(
                    "分段 %d/%d 識別失敗: %s", idx, total_segs, seg_outcome.message,
                )
            elif seg_outcome.text:
                parts.append(seg_outcome.text.strip())
            else:
                logger.info("分段 %d/%d 無語音內容", idx, total_segs)

        if not parts:
            # 全部段落都沒產出：有失敗就回報失敗，否則是真的沒聲音
            return last_failure or AsrOutcome(text="")

        merged = _merge_text_overlap_parts(parts)
        logger.info("分段識別完成: %d 段拼接 → %d 字", total_segs, len(merged))
        return AsrOutcome(text=merged)

    @staticmethod
    def _capture_target_window() -> int:
        """記下當前前景視窗，作為稍後貼上的預期目標（U9）。

        取不到時回 0（= 不檢查）：偵測失敗不該癱瘓貼上這個主功能。
        """
        try:
            from utils.clipboard import foreground_window

            return foreground_window()
        except Exception as err:  # noqa: BLE001
            logger.warning("記錄目標視窗失敗: %s", err)
            return 0

    def _notify_llm_not_configured(self, gen: int | None = None) -> None:
        """LLM 從未配置的一次性引導提示（U1）。

        「還沒設定」不是失敗，不該每句話都彈一次，更不該叫用戶去檢查網絡。
        """
        if gen is None:
            if self._llm_hint_shown:
                return
            self._llm_hint_shown = True
        else:
            with self._processing_lock:
                if self._flow_gen != gen or self._llm_hint_shown:
                    return
                self._llm_hint_shown = True
        logger.info("LLM 未配置，顯示一次性引導提示")
        if gen is None:
            self._invoke_gui("notify_warning", (str, self._LLM_NOT_CONFIGURED_HINT))
        else:
            self._invoke_flow_text("notify_flow_warning", self._LLM_NOT_CONFIGURED_HINT, gen)

    def _provider_name(self, key: str) -> str:
        """服務商 key → 顯示名（搵唔到就用返 key）。"""
        if not self._config:
            return key
        return self._config.llm.providers.get(key, {}).get("name", key) or key

    def _notify_actual_llm(
        self, result, expect_provider: str = "", expect_model: str = "",
        gen: int | None = None,
    ) -> None:
        """實際用嘅服務商／模型同設定唔同就明示告知（U14 擴充）。

        只比 provider 唔夠：設定頁曾經會靜默把「重新潤色模型」改寫成主服務商
        嘅模型（DEVLOG 2026-08-23），同一個 provider 換咗模型，用戶一樣係
        「同我設定嘅有出入」而且完全冇提示。
        """
        if not self._config:
            return
        expect_provider = expect_provider or self._config.llm.active_provider
        used_provider = getattr(result, "used_provider", "") or ""
        used_model = getattr(result, "used_model", "") or ""

        if used_provider and used_provider != expect_provider:
            logger.warning(
                "LLM 服務商同設定唔同：設定=%s 實際=%s", expect_provider, used_provider,
            )
            message = (
                f"⚠ 本次潤色由「{self._provider_name(used_provider)}」"
                f"（{used_provider}）完成，同設定嘅"
                f"「{self._provider_name(expect_provider)}」唔同"
            )
            if gen is None:
                self._invoke_gui("notify_warning", (str, message))
            else:
                self._invoke_flow_text("notify_flow_warning", message, gen)
            return

        # 同一個服務商但模型唔同 —— expect_model 為空代表「跟服務商預設」，
        # 冇明確期望就唔好嘈。
        if expect_model and used_model and used_model != expect_model:
            logger.warning(
                "LLM 模型同設定唔同：設定=%s 實際=%s", expect_model, used_model,
            )
            message = (
                f"⚠ 本次潤色實際用咗模型「{used_model}」，"
                f"同設定嘅「{expect_model}」唔同 —— 請到 設定 → LLM 檢查"
            )
            if gen is None:
                self._invoke_gui("notify_warning", (str, message))
            else:
                self._invoke_flow_text("notify_flow_warning", message, gen)

    @staticmethod
    def _run_meta(result) -> dict:
        """由 LLMResult 抽出要帶返上層 UI 嘅執行資訊。"""
        return {
            "elapsed_time": getattr(result, "elapsed_time", 0.0),
            "used_provider": getattr(result, "used_provider", "") or "",
            "used_model": getattr(result, "used_model", "") or "",
            "reasoning_chars": int(getattr(result, "reasoning_chars", 0) or 0),
        }

    def _format_llm_run_line(self, result, role_id: str = "") -> str:
        """做完一次潤色之後畀用戶睇嘅一行摘要（耗時／模型／角色）。

        主語音管線一直有 `[計時] 錄音 … | ASR … | LLM …`，但重新潤色同潤色
        選取文字完全冇 —— 用戶等咗幾十秒都唔知發生過咩事（2026-08-23 回報）。
        """
        parts = [f"LLM {getattr(result, 'elapsed_time', 0.0):.1f}s"]
        used_model = getattr(result, "used_model", "") or ""
        if used_model:
            parts.append(f"模型: {used_model}")
        used_provider = getattr(result, "used_provider", "") or ""
        if used_provider:
            parts.append(f"服務商: {self._provider_name(used_provider)}")
        role_name = self._role_display_name(role_id)
        if role_name:
            parts.append(f"角色: {role_name}")
        # 思考輸出字數 = 「思考模式有冇生效」嘅實證，唔使靠猜
        thinking = int(getattr(result, "reasoning_chars", 0) or 0)
        if thinking:
            parts.append(f"思考 {thinking} 字")
        return "[計時] " + " | ".join(parts)

    def _role_display_name(self, role_id: str = "") -> str:
        """角色 ID → 顯示名；解析唔到就返空字串（唔好拋，呢個淨係顯示用）。"""
        if not self._config:
            return ""
        try:
            from llm.roles import resolve_role

            role = resolve_role(
                role_id or self._config.llm.active_role,
                self._config.llm.custom_roles,
                self._config.llm.builtin_overrides,
            )
            return role.name or ""
        except Exception as err:
            logger.debug("角色名稱解析失敗: %s", err)
            return ""

    def _polish_timeout_for(self, text: str, timeout_scale: float = 1.0) -> float:
        """算出本次潤色的逾時預算（秒）。

        取「設定值×倍數」同「按輸入長度估算」兩者較大值 —— 短句用設定值，
        長文本自動放寬，避免長選取文字／長逐字稿 100% 逾時失敗。
        `polish_timeout=0`（舊註解寫「不限制」）視為設定頁上限，唔係真無限。
        """
        base = self._config.llm.polish_timeout if self._config else 0.0
        if not isinstance(base, (int, float)) or base <= 0:
            base = self._POLISH_TIMEOUT_UNLIMITED
        else:
            # polish_timeout 而家係「停滯容忍」，總時長要闊過佢，否則推理
            # 模型思考完＋輸出完之前就已經爆錶（實測泰翻角色 7–9s 起跳）。
            base = float(base) * self._POLISH_TOTAL_FACTOR
        by_length = len(text) * self._POLISH_SECONDS_PER_CHAR
        return min(max(base * timeout_scale, by_length), self._POLISH_TIMEOUT_MAX)

    def _polish_stall_for(self) -> float:
        """停滯容忍（秒）：連續咁耐冇任何 delta 就中止。

        直接沿用用戶設定嘅 polish_timeout —— 對用戶嚟講「潤色最多等幾耐冇
        反應」正正就係呢個意思。0／壞值 → _POLISH_STALL_DEFAULT。
        """
        base = self._config.llm.polish_timeout if self._config else 0.0
        if not isinstance(base, (int, float)) or base <= 0:
            return self._POLISH_STALL_DEFAULT
        return max(float(base), self._POLISH_STALL_MIN)

    def _try_llm_polish(
        self, text: str, role_override: str = "", llm_processor=None,
        timeout_scale: float = 1.0,
        expect_provider: str = "", expect_model: str = "",
        abort_gen: int | None = None,
        abort_check: Callable[[], bool] | None = None,
    ):
        """嘗試用 LLM 潤色文字。返回結構化狀態。

        Args:
            text: 要潤色的文字
            role_override: 覆蓋角色 ID，空字串使用預設角色
            llm_processor: 覆蓋 LLM 處理器，None 使用預設處理器
            timeout_scale: polish_timeout 的倍數。逾時上限一律套用於**所有**
                           路徑 —— 舊設計只有主語音管線套，重新潤色／潤色選取／
                           歷史重處理／檔案轉譯全部無限等，服務商送 keep-alive
                           心跳時就永遠卡死（2026-08-22 日誌實證）。批次路徑
                           （檔案轉譯逐段）用較大倍數，但仍然有限。
            expect_provider: 呼叫端預期嘅服務商 key（空 = 主服務商）。實際同
                           預期唔同就通知用戶 —— 重新潤色有自己嘅服務商設定，
                           一律同主服務商比會永遠誤報或永遠唔報。
            expect_model:  呼叫端預期嘅模型名（空 = 跟服務商預設，唔檢查）。
            abort_gen:     流程代號。提供時 `should_stop` 會同時檢查「代號失效」
                           （用戶喺浮窗撳「中斷」），令 LLM 呼叫立即中止。

        Returns:
            LLMResultStatus: 結構化狀態（含 success, text, was_processed, error）
        """
        from llm.deadline import PolishDeadline
        from llm.processor import LLMResultStatus

        processor = llm_processor or self._llm
        if processor is None:
            return LLMResultStatus(
                success=False,
                text=text,
                was_processed=False,
                error=""
            )

        try:
            from llm.roles import resolve_role

            role_id = role_override or (self._config.llm.active_role if self._config else "default")
            custom_roles = self._config.llm.custom_roles if self._config else []
            overrides = self._config.llm.builtin_overrides if self._config else {}
            role = resolve_role(role_id, custom_roles, overrides)

            # 取得熱詞上下文（供 LLM 參考）
            hotword_ctx: list[str] = []
            if self._hotword:
                hotword_ctx = self._hotword.get_similar_context(text)

            if abort_gen is None:
                self._invoke_gui("set_status", (str, "LLM 處理中..."))
            else:
                self._invoke_flow_text("set_flow_status", "LLM 處理中...", abort_gen)

            # 逾時保護：停滯（連續冇輸出）或超總時長就停，貼出未潤色原文。
            # 推理模型思考期會持續送 reasoning_content，client 收到就會
            # notify_progress()，所以長思考唔會被誤殺。
            deadline = PolishDeadline(
                stall_seconds=self._polish_stall_for(),
                total_seconds=self._polish_timeout_for(text, timeout_scale),
            )
            should_stop = deadline
            cancel_check = abort_check
            if abort_gen is not None:
                prior_cancel = cancel_check

                def combined_cancel() -> bool:
                    return self._flow_cancelled(abort_gen) or (
                        prior_cancel is not None and prior_cancel()
                    )

                cancel_check = combined_cancel
            if cancel_check is not None:
                # 用戶喺浮窗撳「中斷」→ 代號失效 → 連 LLM 呼叫一齊立即中止。
                # 用 _CancelledStop 而唔係包 lambda：client 靠
                # should_stop.notify_progress() 重置停滯計時，純 lambda 會令推理
                # 模型思考期又再被誤殺（見 _CancelledStop docstring）。
                should_stop = _CancelledStop(
                    deadline, cancel_check,
                )
            # read timeout 獨立於潤色預算：只用嚟兜「socket 真係死咗」。
            request_timeout = max(
                deadline.stall_seconds, self._POLISH_MIN_READ_TIMEOUT,
            )

            logger.info("LLM 潤色中...")
            result = processor.process(
                text=text,
                role=role,
                hotword_context=hotword_ctx,
                should_stop=should_stop,
                request_timeout=request_timeout,
            )

            # 逾時觸發 → 丟棄半截潤色，回傳原文
            if result.was_stopped:
                logger.warning(
                    "LLM 潤色逾時（%s），貼出未潤色原文",
                    deadline.describe() or "用戶中止",
                )
                return LLMResultStatus(
                    success=False,
                    text=text,
                    was_processed=True,
                    error="潤色逾時",
                    **self._run_meta(result),
                )

            # 撞到 max_tokens 上限 → 丟棄半截潤色，回傳原文
            # 寧可不潤色，也不要讓使用者後半段講的話憑空消失
            if result.truncated:
                logger.warning(
                    "LLM 回覆被截斷（max_tokens 不足），貼出未潤色原文",
                )
                message = "潤色結果被截斷，已貼出未潤色原文\n請到 設定 → LLM 調高 Max Tokens"
                if abort_gen is None:
                    self._invoke_gui("notify_warning", (str, message))
                else:
                    self._invoke_flow_text("notify_flow_warning", message, abort_gen)
                return LLMResultStatus(
                    success=False,
                    text=text,
                    was_processed=True,
                    error="潤色回覆被 max_tokens 截斷",
                    **self._run_meta(result),
                )

            # 從未配置服務商 → 不是失敗，不往結果區塞錯誤行（U1）
            if getattr(result, "not_configured", False):
                logger.info("LLM 尚未配置，直接沿用原文")
                return LLMResultStatus(
                    success=False,
                    text=text,
                    was_processed=False,
                    error=result.error,
                    not_configured=True,
                    **self._run_meta(result),
                )

            # 有錯誤 → 顯示到主視窗讓用戶知道
            if result.error:
                error_msg = f"[LLM] {result.error}"
                logger.warning(error_msg)
                if abort_gen is None:
                    self._invoke_gui("append_result", (str, error_msg))
                else:
                    self._invoke_flow_text("append_flow_result", error_msg, abort_gen)
                return LLMResultStatus(
                    success=False,
                    text=text,
                    was_processed=True,
                    error=result.error,
                    **self._run_meta(result),
                )

            # 實際服務商／模型同設定唔同 → 明示告知（U14）
            self._notify_actual_llm(result, expect_provider, expect_model, abort_gen)

            # 參數容錯警告 → 通知用戶
            if result.warnings:
                for w in result.warnings:
                    logger.warning(w)
                    message = f"[提示] {w}"
                    if abort_gen is None:
                        self._invoke_gui("append_result", (str, message))
                    else:
                        self._invoke_flow_text("append_flow_result", message, abort_gen)

            if result.text and result.text != text:
                # 只記長度不記內容：呢個函數同時服務「潤色選取文字」，來源係
                # 用戶當下剪貼板，可能係密碼或私訊。_run_polish_selection 特登
                # 只記長度（見該函數註解），呢度全文落 log 就會抵銷咗嗰個防護
                # ——用戶常把 app.log 貼上 issue。全文只喺用戶主動開 DEBUG 先記。
                logger.info(
                    "LLM 潤色完成: %d 字 → %d 字", len(text), len(result.text),
                )
                logger.debug("LLM 潤色: %s → %s", text, result.text)
                return LLMResultStatus(
                    success=True,
                    text=result.text,
                    was_processed=True,
                    error="",
                    **self._run_meta(result),
                )

            # LLM 返回相同文本（無變化）
            return LLMResultStatus(
                success=True,
                text=result.text or text,
                was_processed=True,
                error="",
                **self._run_meta(result),
            )

        except Exception as err:
            logger.error("LLM 潤色失敗: %s", err, exc_info=True)
            error_msg = f"[LLM 異常] {err}"
            if abort_gen is None:
                self._invoke_gui("append_result", (str, error_msg))
            else:
                self._invoke_flow_text("append_flow_result", error_msg, abort_gen)
            return LLMResultStatus(
                success=False,
                text=text,
                was_processed=True,
                error=str(err)
            )

    def _polish_transcription_text(self, text: str, file_path: Path) -> str | None:
        """將轉錄文本送入 LLM 優化，保存為 _polished.txt。"""
        _CHUNK_SIZE = 1500

        if self._abort_requested():
            return None
        self._invoke_gui("set_status", (str, "LLM 優化中..."))

        try:
            if len(text) <= _CHUNK_SIZE:
                result = self._try_llm_polish(
                    text,
                    timeout_scale=self._FILE_POLISH_TIMEOUT_SCALE,
                    abort_check=self._abort_requested,
                )
                # Bug 修復：只有成功時才保存
                if not result.success:
                    logger.info("LLM 優化失敗，跳過保存: %s", result.error or "unknown error")
                    return None
                polished = result.text
            else:
                polished = self._polish_chunked(text, _CHUNK_SIZE)

            if self._abort_requested():
                logger.info("文件 LLM 優化已取消，唔寫出檔案")
                return None
            if not polished:
                logger.info("LLM 優化無變化，跳過保存")
                self._invoke_gui("append_result", (str, "[LLM 優化] 無變化，跳過保存"))
                return None

            p = file_path if isinstance(file_path, Path) else Path(file_path)
            polished_path = p.with_name(f"{p.stem}_polished").with_suffix(".txt")
            polished_path.write_text(polished, encoding="utf-8")
            logger.info("LLM 優化結果已保存: %s", polished_path)
            return polished

        except Exception as err:
            logger.error("LLM 優化失敗: %s", err, exc_info=True)
            self._invoke_gui("append_result", (str, f"[LLM 優化失敗] {err}"))
            return None

    def _polish_chunked(self, text: str, chunk_size: int) -> str:
        """分段 LLM 優化長文本（帶跨段上下文）。

        將文本按 chunk_size 切片後，呼叫 transcribe.file_transcriber 中的
        polish_transcription_with_context()，使每段送 LLM 時都帶前 N 段的
        (原文, 潤色) 對照，緩解段間術語/人名不一致問題。

        該 helper 自動使用 enable_history=False 的 role 副本，
        不會污染主錄音的對話歷史。
        """
        from transcribe.file_transcriber import polish_transcription_with_context
        from transcribe.srt_writer import smart_split
        from llm.roles import resolve_role

        sentences = smart_split(text)
        if not sentences:
            return self._try_llm_polish(
                text,
                timeout_scale=self._FILE_POLISH_TIMEOUT_SCALE,
                abort_check=self._abort_requested,
            ).text

        chunks: list[str] = []
        current: list[str] = []
        current_len = 0

        for sentence in sentences:
            if current_len + len(sentence) > chunk_size and current:
                chunks.append("\n".join(current))
                current = [sentence]
                current_len = len(sentence)
            else:
                current.append(sentence)
                current_len += len(sentence)
        if current:
            chunks.append("\n".join(current))

        if self._llm is None or self._config is None:
            # 無 LLM：fallback 到逐段呼叫（保留既有錯誤路徑）
            return "\n".join(
                self._try_llm_polish(
                    c,
                    timeout_scale=self._FILE_POLISH_TIMEOUT_SCALE,
                    abort_check=self._abort_requested,
                ).text
                for c in chunks if not self._abort_requested()
            )

        # 解析當前角色（一次性）
        role = resolve_role(
            self._config.llm.active_role,
            self._config.llm.custom_roles,
            self._config.llm.builtin_overrides,
        )

        def _on_chunk_start(idx: int, total: int) -> None:
            self._invoke_gui(
                "update_transcribe_progress",
                (float, 0.95 + 0.05 * (idx + 1) / total),
                (str, f"LLM 優化中 {idx + 1}/{total}..."),
            )

        polished_parts = polish_transcription_with_context(
            chunks=chunks,
            llm_processor=self._llm,
            role=role,
            on_chunk_start=_on_chunk_start,
            # 逐段預算按最長那段算（各段長度相近，chunk_size 上限一致）
            request_timeout=self._polish_timeout_for(
                max(chunks, key=len), self._FILE_POLISH_TIMEOUT_SCALE,
            ),
            stall_timeout=self._polish_stall_for(),
            should_cancel=self._abort_requested,
        )
        return "\n".join(polished_parts)

    # ─── GUI 回調 ──────────────────────────────────────────

    def _on_gui_quit(self) -> None:
        """托盤退出。"""
        if self._main_window:
            self._main_window.force_close()
        if self._qt_app:
            self._qt_app.quit()

    def _on_copy_result(self) -> None:
        """複製最後一次識別結果。"""
        if self._last_result:
            from utils.clipboard import ClipboardManager
            if ClipboardManager.set_text(self._last_result):
                logger.info("已複製結果到剪貼板")
            else:
                logger.error("複製結果到剪貼板失敗")

    def _on_clear_memory(self) -> None:
        """清除 LLM 歷史。"""
        if self._llm:
            self._llm.clear_history()
            logger.info("LLM 記憶已清除")

    def _on_add_hotword(self) -> None:
        """快速添加熱詞（彈出輸入框）。"""
        try:
            from PySide6.QtWidgets import QInputDialog
            word, ok = QInputDialog.getText(
                self._main_window, "添加熱詞", "輸入熱詞："
            )
            if ok and word.strip():
                if self._hotword:
                    self._hotword.add_hotword(word.strip())
                    logger.info("已添加熱詞: %s", word.strip())
        except Exception as err:
            logger.error("添加熱詞失敗: %s", err)

    def _on_add_rectify(self) -> None:
        """快速添加糾錯記錄。"""
        try:
            from PySide6.QtWidgets import QInputDialog
            text, ok = QInputDialog.getText(
                self._main_window, "添加糾錯",
                "格式: 錯誤詞 → 正確詞\n例如: 語音識別 → 語音辨識"
            )
            if ok and "→" in text:
                parts = text.split("→", 1)
                wrong = parts[0].strip()
                right = parts[1].strip()
                if wrong and right and self._hotword:
                    self._hotword.add_rectify(wrong, right)
                    logger.info("已添加糾錯: %s → %s", wrong, right)
        except Exception as err:
            logger.error("添加糾錯失敗: %s", err)

    def _on_transcribe_requested(self) -> None:
        """托盤「文件轉錄」菜單：開啟文件選擇對話框。"""
        if self._main_window:
            self._main_window.open_file_dialog()

    def _on_files_dropped(self, paths: list, file_cfg=None) -> None:
        """處理拖放或選擇的媒體文件列表。

        Args:
            paths: 媒體文件路徑列表
            file_cfg: TranscribeTab 當前 UI 設定；None 時退化為 self._config.file
        """
        if not paths:
            return
        # iter 3 Bug E：atomic check-and-set，與 _is_processing 對稱修復。
        # 雖然目前呼叫路徑（Qt 信號）為主線程序列化，仍加 Lock 以防未來跨線程呼叫。
        with self._transcribing_lock:
            if self._is_transcribing:
                logger.warning("轉錄進行中，拒絕新的轉錄請求")
                if self._main_window:
                    self._main_window._tray.show_message("CC語音", "轉錄進行中，請等待完成")
                return
            if self._asr_process is None or not self._asr_process.is_running:
                logger.warning("ASR 未就緒，無法轉錄文件")
                if self._main_window:
                    self._main_window._tray.show_message("CC語音", "ASR 模型未就緒，無法轉錄")
                self._invoke_gui("on_transcribe_batch_finished")
                return
            # 同 claim 放喺同一臨界區，避免中斷剛 set 後被呢度 clear 吞掉。
            self._abort_event.clear()
            self._is_transcribing = True
        cfg = file_cfg if file_cfg is not None else self._config.file
        # spawn 失敗（shutdown 中或 thread.start 例外）必須 reset _is_transcribing
        try:
            worker = self._spawn_worker(
                self._transcribe_files,
                args=(list(paths), cfg),
                name="transcribe-worker",
            )
            if worker is None:
                with self._transcribing_lock:
                    self._is_transcribing = False
        except BaseException:
            with self._transcribing_lock:
                self._is_transcribing = False
            raise

    def _transcribe_files(self, paths: list, file_cfg=None) -> None:
        """在後台線程中執行文件轉錄（逐個處理）。

        批次外層 try/finally 確保：
        - 整批結束後呼叫 on_transcribe_batch_finished 解除 UI 忙碌態
        - 無論成功 / 例外都統一收尾（隱藏進度條、重置狀態列）
        """
        from transcribe.file_transcriber import FileTranscriber
        transcriber = FileTranscriber(self._asr_process)
        file_cfg = file_cfg if file_cfg is not None else self._config.file

        with self._transcribing_lock:
            self._active_transcriber = transcriber
        if self._abort_event.is_set():
            transcriber.cancel()

        any_success = False
        any_failure = False

        try:
            for file_path in paths:
                # 轉錄唔與錄音互斥，唔可以用 `_flow_gen`（否則一開新錄音就誤取消
                # 成批轉錄）。改用 `_abort_event` —— 只有真「中斷」先會 set。
                if self._abort_event.is_set():
                    logger.info("文件轉錄已中斷，停止批次")
                    break
                fp_str = str(file_path)
                logger.info("開始轉錄: %s", file_path)
                self._invoke_gui("show_progress")
                self._invoke_gui(
                    "update_file_status", (str, fp_str), (str, "轉錄中..."),
                )

                try:
                    result = transcriber.transcribe(
                        file_path=file_path,
                        on_progress=lambda r, m: self._invoke_gui(
                            "update_transcribe_progress",
                            (float, r), (str, m),
                        ),
                        save_srt=file_cfg.save_srt,
                        save_txt=file_cfg.save_txt,
                        save_json=file_cfg.save_json,
                    )
                except Exception as err:
                    logger.error("轉錄例外 %s: %s", file_path, err, exc_info=True)
                    result = None

                if self._abort_event.is_set():
                    logger.info("文件轉錄已取消：%s", file_path)
                    self._invoke_gui(
                        "update_file_status", (str, fp_str), (str, "已取消"),
                    )
                    break

                if result and result.text:
                    summary = (
                        f"轉錄完成: {file_path.name} | "
                        f"{result.segment_count} 段, "
                        f"{result.duration:.0f}s, "
                        f"耗時 {result.elapsed:.1f}s"
                    )
                    logger.info("轉錄完成: %s", summary)
                    self._invoke_gui("append_result", (str, summary))

                    if file_cfg.llm_polish and self._llm is not None:
                        self._invoke_gui(
                            "update_file_status",
                            (str, fp_str), (str, "LLM 優化中..."),
                        )
                        polished = self._polish_transcription_text(
                            result.text, file_path,
                        )
                        if self._abort_event.is_set():
                            self._invoke_gui(
                                "update_file_status", (str, fp_str), (str, "已取消"),
                            )
                            break
                        if polished:
                            self._invoke_gui("append_result", (str,
                                f"[LLM 優化] 已保存: {file_path.stem}_polished.txt",
                            ))

                    self._invoke_gui(
                        "update_file_status", (str, fp_str), (str, "完成"),
                    )
                    any_success = True
                else:
                    logger.warning("轉錄失敗或無內容: %s", file_path)
                    self._invoke_gui(
                        "update_file_status", (str, fp_str), (str, "失敗"),
                    )
                    any_failure = True
        finally:
            # iter 3 Bug E：用 lock reset，與 _on_files_dropped 對稱
            with self._transcribing_lock:
                self._is_transcribing = False
                if self._active_transcriber is transcriber:
                    self._active_transcriber = None
            # 批次收尾：解除按鈕忙碌狀態 + 單一可取消 timer 收起進度條
            self._invoke_gui("on_transcribe_batch_finished")
            if not self._abort_event.is_set():
                if any_success:
                    batch_status = "完成"
                elif any_failure:
                    batch_status = "失敗"
                else:
                    batch_status = "就緒"
                self._invoke_gui("set_status", (str, batch_status))

    def _apply_config(self, new_config: AppConfig) -> None:
        """應用新配置（從設置窗口）。

        操作順序：先嘗試不可逆的 ASR 重啟/重建，成功後才提交配置和更新子系統。
        這樣在 ASR 操作失敗時無需回滾任何狀態。
        """
        old_config = self._config

        # 1. 先嘗試不可逆操作：ASR 模型切換必須重建子進程
        #    AudioConfig（max_recording_seconds/long_audio_threshold/segment_seconds/
        #    segment_overlap）四個欄位只在主進程使用，從未傳進 ASR 子進程
        #    （core/asr_process.py 的 ASRProcess() 建構只吃 model_dir/model_info），
        #    故 audio 欄位變更不需要、也不應該觸發 ASR restart（v3.9.3 移除誤觸發）。
        asr_changed = old_config.asr != new_config.asr

        if asr_changed:
            # 模型切換：必須 stop + _init_asr() 重建（restart 不會換模型）
            if not self._apply_config_recreate_asr(new_config):
                return  # 重建失敗，配置未變更

        # 2. ASR 成功（或不需要重啟）→ 提交配置
        self._config = new_config
        ConfigManager.save(new_config)
        logger.info("配置已更新並保存")


        # 3. 更新快捷鍵（如果改變了）
        if old_config.shortcut != new_config.shortcut:
            if self._hotkey:
                sc = new_config.shortcut
                self._hotkey.update_config(
                    key=sc.key,
                    threshold=sc.threshold,
                    suppress=sc.suppress,
                )
                logger.info("快捷鍵已更新: key=%s, threshold=%.1f, suppress=%s",
                            sc.key, sc.threshold, sc.suppress)

            # 重新潤色鍵 / 模式 / 閾值 — 任一變更都重建 listener
            old_rp = (old_config.shortcut.repolish_key,
                      old_config.shortcut.repolish_instant,
                      old_config.shortcut.threshold)
            new_rp = (new_config.shortcut.repolish_key,
                      new_config.shortcut.repolish_instant,
                      new_config.shortcut.threshold)
            if old_rp != new_rp:
                self._stop_repolish_hotkey()
                if new_config.shortcut.repolish_key:
                    self._repolish_hotkey = self._make_repolish_hotkey(new_config.shortcut)
                    self._repolish_hotkey.start()
                    logger.info("重新潤色快捷鍵已更新: %s", new_config.shortcut.repolish_key)

            # 潤色選取文字鍵 / 模式 / 閾值 — 任一變更都重建 listener
            old_ps = (old_config.shortcut.polish_selection_key,
                      old_config.shortcut.polish_selection_instant,
                      old_config.shortcut.threshold)
            new_ps = (new_config.shortcut.polish_selection_key,
                      new_config.shortcut.polish_selection_instant,
                      new_config.shortcut.threshold)
            if old_ps != new_ps:
                self._stop_polish_selection_hotkey()
                if new_config.shortcut.polish_selection_key:
                    self._polish_selection_hotkey = self._make_polish_selection_hotkey(new_config.shortcut)
                    self._polish_selection_hotkey.start()
                    logger.info("潤色選取文字快捷鍵已更新: %s", new_config.shortcut.polish_selection_key)

        # 4. 更新 LLM 處理器（如果配置改變了）
        if old_config.llm != new_config.llm:
            if self._llm is not None:
                self._llm.update_config(new_config.llm)
                logger.info("LLM 配置已即時更新")
            elif new_config.llm.enabled:
                self._init_llm()
                logger.info("LLM 處理器已新建")

        # 5. 更新文字後處理（繁體轉換等）
        if old_config.output != new_config.output:
            from core.text_processor import TextProcessor
            self._text_processor = TextProcessor(new_config.output)
            logger.info("文字處理配置已更新")

        # 6. 更新熱詞管理器（如果配置改變了）
        if old_config.hotword != new_config.hotword:
            if self._hotword:
                self._hotword.reload(new_config.hotword)
                logger.info("熱詞管理器已重新載入")
            elif new_config.hotword.enabled:
                # 停用後再啟用：manager 是 None，必須重建（對稱於第 4 步的 LLM）。
                # 缺這個分支時熱詞分頁會變成永久死頁，重啟程式才能救（R14）。
                self._init_hotword()
                logger.info("熱詞管理器已新建")
            # 重建或關閉都要同步給 UI，否則分頁仍握著舊的（或 None）引用
            self._invoke_gui("set_hotword_manager", (object, self._hotword))

        # 7. 更新錄音器時長上限（如果改變了）
        #    只更新既有 AudioRecorder 實例的上限，下次 start_recording() 生效；
        #    唔會截斷正在錄緊嘅內容（set_max_duration 只改欄位，唔會中止當前錄音）。
        if old_config.audio.max_recording_seconds != new_config.audio.max_recording_seconds:
            if self._recorder:
                self._recorder.set_max_duration(new_config.audio.max_recording_seconds)
                logger.info("錄音時長上限已更新: %.0f 秒", new_config.audio.max_recording_seconds)

        # 8. 更新托盤角色選單
        if old_config.llm.active_role != new_config.llm.active_role or \
                old_config.llm.custom_roles != new_config.llm.custom_roles or \
                old_config.llm.builtin_overrides != new_config.llm.builtin_overrides:
            self._refresh_tray_roles()
            logger.info("角色已切換: %s", new_config.llm.active_role)

        # 9. 桌面浮窗顯示開關變更 → 即時重建（不需重啟程式）
        if old_config.ui.show_indicator != new_config.ui.show_indicator:
            self._invoke_gui("rebuild_recording_indicator")
            logger.info("桌面浮窗顯示設定已變更: %s", new_config.ui.show_indicator)

        # 10. 伺服器模式開關／port 變更 → 整個程式重啟（兩種模式初始化路徑唔同）
        if old_config.server != new_config.server:
            self._restart_app()

    def _apply_config_recreate_asr(self, new_config: AppConfig) -> bool:
        """ASR 模型切換時，stop 舊進程 + _init_asr() 建新進程。

        Bug 6 修復：先停止舊進程再創建新進程，避免 RAM doubling。

        Returns:
            True 重建成功；False 失敗。
        """
        old_config = self._config
        old_asr_process = self._asr_process
        logger.info("ASR 模型配置變更，重建 ASR 子進程...")
        self._invoke_gui("set_status", (str, "ASR 模型重建中..."))

        # Bug 6 修復：先停止舊進程，釋放記憶體
        if old_asr_process and old_asr_process.is_running:
            try:
                # 先取消註冊舊進程的 shutdown callback
                if hasattr(self, "_lifecycle"):
                    self._lifecycle.unregister_shutdown(old_asr_process.stop)
                old_asr_process.stop()
                logger.info("舊 ASR 進程已停止")
            except Exception as exc:
                logger.warning("停止舊 ASR 進程時出錯（已忽略）: %s", exc)

        # 臨時設置 config 讓 _init_asr 讀到新模型（失敗時會恢復）
        self._config = new_config
        try:
            self._asr_process = None
            self._init_asr()
        except Exception as exc:
            # Rollback: 恢復舊 config
            logger.error("ASR 重建失敗，配置已回滾: %s", exc)
            self._config = old_config
            self._invoke_gui("set_status", (str, "ASR 重建失敗，配置未變更"))
            return False

        # 檢查新進程是否成功啟動
        if self._asr_process is None or not self._asr_process.is_running:
            # Rollback: 恢復舊 config
            logger.error("ASR 重建失敗（新進程未成功啟動），配置已回滾")
            self._config = old_config
            self._invoke_gui("set_status", (str, "ASR 重建失敗，配置未變更"))
            return False

        self._invoke_gui("set_status", (str, "就緒"))
        return True

    def _refresh_tray_roles(self) -> None:
        """刷新托盤角色切換子選單。"""
        if not self._main_window or not self._config:
            return
        try:
            from llm.roles import get_all_roles
            all_roles = get_all_roles(
                self._config.llm.custom_roles,
                self._config.llm.builtin_overrides,
            )
            role_items = [
                (rid, cfg.name or rid, is_builtin)
                for rid, cfg, is_builtin in all_roles
            ]
            tray = self._main_window._tray
            tray.update_roles(role_items, self._config.llm.active_role)
        except Exception as err:
            logger.warning("更新角色選單失敗: %s", err)

    def _on_role_switch(self, role_id: str) -> None:
        """托盤選單快速切換角色。"""
        if not self._config:
            return
        new_llm = replace(self._config.llm, active_role=role_id)
        new_config = replace(self._config, llm=new_llm)
        self._config = new_config
        ConfigManager.save(new_config)
        self._refresh_tray_roles()
        logger.info("角色已從托盤切換: %s", role_id)

        if self._main_window:
            tray = self._main_window._tray
            tray.show_message("CC語音", f"角色已切換：{role_id}")

    def _on_startup_toggle(self, enable: bool) -> None:
        """托盤選單切換開機自動啟動。"""
        from utils.startup import set_startup
        set_startup(enable)
        status = "已啟用" if enable else "已停用"
        logger.info("開機自動啟動: %s", status)

        if self._main_window:
            tray = self._main_window._tray
            tray.show_message("CC語音", f"開機自動啟動{status}")

    def _cleanup_gui(self) -> None:
        """清理 GUI 資源。"""
        if self._main_window:
            self._main_window.force_close()

    # ─── 等待循環 ──────────────────────────────────────────

    def _wait_loop(self) -> None:
        """等待退出信號（終端模式）。"""
        while not self._lifecycle.is_shutting_down:
            time.sleep(0.1)

    # ─── 清理回調 ──────────────────────────────────────────

    def _on_shutdown_save_config(self) -> None:
        """關閉時保存配置。"""
        if self._config is not None:
            ConfigManager.save(self._config)

    # ─── 啟動橫幅 ──────────────────────────────────────────

    def _print_banner(self) -> None:
        """顯示啟動資訊到日誌。"""
        sc = self._config.shortcut
        key_display = sc.key.replace("_", " ").title()

        rec_ok = self._recorder is not None and self._recorder.is_open
        asr_ok = self._asr_process is not None and self._asr_process.is_running
        hw_ok = self._hotword is not None
        llm_ok = self._llm is not None
        gui_ok = self._qt_app is not None

        logger.info(
            "CC語音 v%s 啟動完成 | 快捷鍵=%s 閾值=%.2fs | "
            "錄音=%s ASR=%s 熱詞=%s LLM=%s GUI=%s",
            self._config.version, key_display, sc.threshold,
            "OK" if rec_ok else "NO",
            "OK" if asr_ok else "NO",
            "OK" if hw_ok else "OFF",
            "OK" if llm_ok else "OFF",
            "OK" if gui_ok else "OFF",
        )


def _show_crash_message(error: str) -> None:
    """啟動失敗時用 Win32 MessageBox 通知用戶（Console 可能已禁用）。"""
    try:
        from utils.paths import LOG_DIR
        ctypes.windll.user32.MessageBoxW(
            None,
            f"CC語音啟動失敗：\n{error}\n\n詳見日誌：{LOG_DIR}",
            "CC語音 - 啟動錯誤",
            0x10,  # MB_ICONERROR
        )
    except Exception:
        pass
