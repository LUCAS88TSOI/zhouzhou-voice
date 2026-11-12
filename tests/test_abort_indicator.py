"""
浮窗「中斷」按鈕回歸測試（Feature 1）。

喺桌面浮窗加一個「中斷」按鈕：錄音／識別／潤色期間撳佢會取消所有進行中嘅流程
並跳到設定頁 —— 而家 `_navigate_to_settings` 喺 `_BUSY_STATUSES` 下會拒絕開啟，
用戶冇任何途徑跳出去。

機制：流程代號計數器。每個流程開始攞一個新代號；中斷就 bump 代號，令所有
in-flight 截取咗舊代號嘅 worker 失效（避免「中斷後又開始新錄音」令舊 worker 復活）。
"""
from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from utils.config import AppConfig


def _make_voice_app(config):
    """建立 VoiceApp 但唔呼叫 run() / _initialize()，故唔會起 GUI 或 ASR。"""
    from app.app import VoiceApp

    va = VoiceApp()
    va._config = config
    va._main_window = None
    va._asr_process = None
    return va


# ─── 流程代號計數器 ────────────────────────────────────────

def test_begin_flow_increments_and_returns():
    va = _make_voice_app(AppConfig())
    assert va._flow_gen == 0  # __init__ 初始化為 0
    assert va._begin_flow() == 1
    assert va._begin_flow() == 2


def test_flow_cancelled_true_on_stale_gen():
    va = _make_voice_app(AppConfig())
    va._flow_gen = 5
    assert va._flow_cancelled(5) is False   # 同一代號 → 未取消
    assert va._flow_cancelled(4) is True    # 舊代號 → 已取消


def test_recording_and_repolish_claims_are_mutually_exclusive():
    """錄音與重新潤色必須以同一把鎖原子 claim，避免兩邊同時啟動。"""
    va = _make_voice_app(AppConfig())

    assert va._begin_recording_flow() == 1
    assert va._begin_exclusive() is None

    va.abort_current_flow()
    assert va._begin_exclusive() == 3
    assert va._begin_recording_flow() is None
    va._end_exclusive()


# ─── abort_current_flow ────────────────────────────────────

def test_abort_current_flow_invalidates_and_resets():
    va = _make_voice_app(AppConfig())
    stopped: list[int] = []

    class _Recorder:
        is_recording = True

        def stop_recording(self):
            stopped.append(1)
            self.is_recording = False
            return b""

    rec = _Recorder()
    va._recorder = rec
    va._is_processing = True
    va._is_repolishing = True
    calls: list[str] = []
    va._invoke_gui = lambda method, *a: calls.append(method)

    va.abort_current_flow()

    assert va._flow_gen == 1, "中斷必須 bump 代號令所有 in-flight 流程失效"
    assert va._is_processing is False
    assert va._is_repolishing is False
    assert va._is_recording_flow is False
    assert stopped == [1]
    assert rec.is_recording is False
    assert "abort_to_settings" in calls   # 通知 GUI 開啟設定頁


def test_abort_current_flow_skips_stop_when_not_recording():
    va = _make_voice_app(AppConfig())
    stopped = []
    rec = type("R", (), {
        "is_recording": False,
        "stop_recording": lambda self: stopped.append(1),
    })()
    va._recorder = rec

    va.abort_current_flow()

    assert stopped == [], "未錄音時唔應該 stop_recording"
    assert va._flow_gen == 1


def test_abort_current_flow_no_recorder_is_safe():
    va = _make_voice_app(AppConfig())
    va._recorder = None
    calls: list[str] = []
    va._invoke_gui = lambda method, *a: calls.append(method)
    va.abort_current_flow()
    assert va._flow_gen == 1
    assert calls == ["abort_to_settings"]


def test_abort_current_flow_sets_abort_event():
    """背景批次轉錄靠 `_abort_event` 取消 —— 中斷必須 set 佢。"""
    va = _make_voice_app(AppConfig())
    va._recorder = None
    va.abort_current_flow()
    assert va._abort_event.is_set() is True


def test_abort_current_flow_resets_flags_under_lock():
    """中斷要 atomic 咁清 `_is_processing`／`_is_repolishing`（single-flight）。"""
    va = _make_voice_app(AppConfig())
    va._recorder = None
    va._is_processing = True
    va._is_repolishing = True
    va.abort_current_flow()
    assert va._is_processing is False
    assert va._is_repolishing is False


def test_abort_current_flow_cancels_active_transcriber():
    """中斷要落到目前檔案內部，而唔係等下一個檔案先停。"""
    va = _make_voice_app(AppConfig())
    va._recorder = None
    cancelled: list[int] = []
    va._active_transcriber = type(
        "T", (), {"cancel": lambda self: cancelled.append(1)},
    )()

    va.abort_current_flow()

    assert cancelled == [1]


def test_abort_during_recorder_start_stops_the_stale_recording():
    """generation claim 後才中斷時，start_recording 回來不可留下幽靈錄音。"""
    va = _make_voice_app(AppConfig())
    gui_calls: list[str] = []
    va._invoke_gui = lambda method, *args: gui_calls.append(method)
    va._ensure_recorder = lambda: True
    va._capture_target_window = lambda: 0

    class _Recorder:
        is_recording = False

        def start_recording(self):
            va.abort_current_flow()
            self.is_recording = True

        def stop_recording(self):
            self.is_recording = False
            return b""

    va._recorder = _Recorder()
    va._on_recording_start()

    assert va._recorder.is_recording is False
    assert "set_flow_status" not in gui_calls


def test_abort_during_recorder_stop_does_not_reclaim_processing():
    """stop_recording 期間中斷後，舊 release 不可重新把 processing 設成 True。"""
    va = _make_voice_app(AppConfig())
    va._is_recording_flow = True
    va._flow_gen = va._active_flow_gen = 1
    spawned: list[int] = []
    va._spawn_worker = lambda *args, **kwargs: spawned.append(1)

    class _Recorder:
        is_recording = True

        def stop_recording(self):
            self.is_recording = False
            va.abort_current_flow()
            return b"\x00" * 6400

    va._recorder = _Recorder()
    va._on_recording_stop()

    assert va._is_processing is False
    assert spawned == []


# ─── 轉錄用 _abort_event 而非 _flow_gen（唔會被新錄音誤取消）──

def _transcribe_va(monkeypatch):
    """建立可用于驅動 _transcribe_files 嘅 VoiceApp（stub FileTranscriber）。"""
    from transcribe import file_transcriber as ft

    processed: list[str] = []

    class _FakeTranscriber:
        def __init__(self, asr) -> None:
            self.cancelled = False

        def cancel(self) -> None:
            self.cancelled = True

        def transcribe(self, file_path, **kw):
            processed.append(str(file_path))
            return type(
                "R", (), {
                    "text": "x", "segment_count": 1,
                    "duration": 1.0, "elapsed": 1.0,
                },
            )()

    monkeypatch.setattr(ft, "FileTranscriber", _FakeTranscriber)
    va = _make_voice_app(AppConfig())
    va._asr_process = object()
    va._invoke_gui = lambda method, *a: None
    return va, processed


def test_transcribe_not_cancelled_by_flow_gen_change(monkeypatch):
    """新錄音 bump `_flow_gen` 唔應該取消成批轉錄（只有真中斷先取消）。"""
    from pathlib import Path

    va, processed = _transcribe_va(monkeypatch)
    va._flow_gen = 5   # 模擬轉錄期間有新錄音開咗
    va._transcribe_files([Path("a"), Path("b"), Path("c")], va._config.file)
    assert len(processed) == 3, "轉錄唔可以用 _flow_gen 做取消判據"


def test_transcribe_breaks_on_abort_event(monkeypatch):
    """真中斷（_abort_event set）先會取消成批轉錄。"""
    from pathlib import Path

    va, processed = _transcribe_va(monkeypatch)
    va._abort_event.set()
    va._transcribe_files([Path("a"), Path("b"), Path("c")], va._config.file)
    assert processed == [], "中斷後轉錄應該即刻停"


# ─── _run_polish_selection：中斷不可誤判為「逾時」 ──────────

def test_transcribe_abort_is_reported_as_cancelled_not_failed(monkeypatch):
    """目前檔案被中斷後，批次唔可以誤報失敗。"""
    from pathlib import Path

    from transcribe import file_transcriber as ft

    va = _make_voice_app(AppConfig())
    va._asr_process = object()
    calls: list[tuple[str, tuple]] = []
    va._invoke_gui = lambda method, *args: calls.append((method, args))

    class _FakeTranscriber:
        def __init__(self, asr) -> None:
            pass

        def cancel(self) -> None:
            pass

        def transcribe(self, **kwargs):
            va._abort_event.set()
            return None

    monkeypatch.setattr(ft, "FileTranscriber", _FakeTranscriber)
    va._transcribe_files([Path("a")], va._config.file)

    statuses = [args[-1][1] for method, args in calls if method == "set_status"]
    file_statuses = [args[-1][1] for method, args in calls if method == "update_file_status"]
    assert "已取消" in file_statuses
    assert "失敗" not in statuses


def test_file_transcriber_cancel_before_transcribe_is_not_cleared(tmp_path):
    """cancel() 同 transcribe() 之間嘅 race 唔可以被函式開頭 clear 掉。"""
    from transcribe.file_transcriber import FileTranscriber

    transcriber = FileTranscriber(asr_process=None)
    progress: list[str] = []
    transcriber.cancel()

    result = transcriber.transcribe(
        tmp_path / "not-started.wav",
        on_progress=lambda _ratio, message: progress.append(message),
    )

    assert result is None
    assert progress == ["已取消"]


def test_polish_selection_abort_does_not_report_timeout(monkeypatch):
    """只要代號失效（中斷），就算 _try_llm_polish 回報「潤色逾時」都唔可以
    再彈「逾時」誤導 —— 中斷優先（revisualizer H1 修復）。"""
    from dataclasses import replace

    from llm.processor import LLMResultStatus

    from utils.config import AppConfig

    va = _make_voice_app(replace(AppConfig(), output=replace(
        AppConfig().output, paste_mode=False,
    )))
    va._build_repolish_processor = lambda: (object(), "")
    warnings: list = []

    def fake_try(text, **kw):
        va._flow_gen += 1      # 模擬中斷同時發生
        return LLMResultStatus(
            success=False, text=text, was_processed=True, error="潤色逾時",
        )

    va._try_llm_polish = fake_try
    va._invoke_gui = lambda method, *a: warnings.append((method, a))
    monkeypatch.setattr(
        "utils.clipboard.ClipboardManager.capture_selection", lambda: "選取文字",
    )

    va._run_polish_selection()

    assert not any(m == "notify_warning" and "逾時" in str(a) for m, a in warnings), (
        "中斷唔應該被誤判成「潤色逾時」"
    )


# ─── _process_audio 早退 ───────────────────────────────────

def test_process_audio_bails_when_flow_cancelled():
    """代號已失效 → _process_audio 喺任何 ASR／LLM 之前就早退（唔貼低原文）。"""
    va = _make_voice_app(AppConfig())
    calls: list[str] = []
    va._invoke_gui = lambda method, *a: calls.append(method)
    va._ensure_asr = lambda: (_ for _ in ()).throw(
        AssertionError("已取消流程唔應該呼叫 ASR")
    )
    va._flow_gen = 0
    # gen=999 ≠ 0 → 取消
    va._process_audio(b"\x00" * 6400, gen=999)
    assert "set_status" not in calls, "舊 worker 唔可以用就緒狀態覆蓋新流程"
    assert va._is_processing is False, "早退後必須釋放處理 flag"


# ─── RecordingIndicator ────────────────────────────────────

def test_asr_wait_can_be_cancelled_before_send():
    """取消檢查為 True 時唔應送入 ASR queue。"""
    import queue

    from core.asr_process import ASRProcess, ASRRequest

    asr = ASRProcess(model_dir="nonexistent")
    asr._queue_in = queue.Queue()
    request = ASRRequest(task_id="cancelled", audio_data=b"")

    with pytest.raises(InterruptedError):
        asr.send_and_wait(request, should_cancel=lambda: True)

    assert asr._queue_in.empty()


def test_process_audio_abort_during_asr_stops_followup_gui_updates():
    """ASR 回來前被中斷，唔可以再排警告、結果或終結狀態。"""
    from app.app import AsrOutcome

    va = _make_voice_app(AppConfig())
    calls: list[str] = []
    va._invoke_gui = lambda method, *args: calls.append(method)
    va._flow_gen = 1

    def recognize(_audio, abort_gen=None):
        va._flow_gen += 1
        return AsrOutcome(text="舊流程結果")

    va._try_recognize = recognize
    va._process_audio(b"\x00" * 6400, gen=1)

    assert calls == ["set_flow_status"], "中斷後只容許 ASR 前已送出嘅狀態"


@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication

    try:
        return QApplication.instance() or QApplication(sys.argv)
    except ImportError:
        pytest.skip("未安裝 PySide6")


def test_indicator_has_abort_button(qapp):
    from PySide6.QtCore import Qt

    from gui.recording_indicator import RecordingIndicator

    ind = RecordingIndicator()
    btn = ind._abort_btn
    assert btn is not None
    assert btn.focusPolicy() == Qt.FocusPolicy.NoFocus, "中斷掣不可搶鍵盤焦點"
    ind.deleteLater()


def test_abort_button_emits_signal(qapp):
    from gui.recording_indicator import RecordingIndicator

    ind = RecordingIndicator()
    seen: list = []
    ind.abort_requested.connect(lambda: seen.append(1))
    ind._abort_btn.click()
    assert seen == [1]
    ind.deleteLater()


def test_abort_button_hidden_on_done_state(qapp):
    from gui.recording_indicator import (
        STATE_DONE, STATE_RECORDING, RecordingIndicator,
    )

    ind = RecordingIndicator()
    ind.set_state(STATE_RECORDING)
    assert ind._abort_btn.isVisibleTo(ind) is True
    ind.set_state(STATE_DONE)
    assert ind._abort_btn.isVisibleTo(ind) is False
    ind.deleteLater()


# ─── MainWindow ────────────────────────────────────────────

def test_on_indicator_abort_calls_controller():
    from gui.main_window import MainWindow

    class _Ctrl:
        def __init__(self) -> None:
            self.n = 0

        def abort_current_flow(self) -> None:
            self.n += 1

    class _Owner:
        _app_controller = _Ctrl()

    MainWindow._on_indicator_abort(_Owner())
    assert _Owner._app_controller.n == 1


def test_abort_to_settings_resets_status_and_navigates():
    from gui.main_window import STATUS_READY, MainWindow

    class _Owner:
        def __init__(self) -> None:
            self.status = None
            self.shown: list[str] = []
            self.nav: int = 0

        def set_status(self, s: str) -> None:
            self.status = s

        def showNormal(self) -> None:
            self.shown.append("n")

        def activateWindow(self) -> None:
            self.shown.append("a")

        def raise_(self) -> None:
            self.shown.append("r")

        def _navigate_to_settings(self) -> None:
            self.nav += 1

    owner = _Owner()
    MainWindow.abort_to_settings(owner)

    assert owner.status == STATUS_READY, "必須先解除 _BUSY_STATUSES"
    assert owner.nav == 1, "必須跳到設定頁"
    assert owner.shown == ["n", "a", "r"]
