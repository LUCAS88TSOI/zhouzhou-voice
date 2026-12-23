"""
推理模型（reasoning model）潤色逾時回歸測試。

實測日誌（2026-08-23，v3.9.7）：

    10:42:06.397  LLM 處理開始: 角色=泰翻, 訊息數=2, 文字長度=8
    10:42:16.394  SSE 串流讀取中偵測到 should_stop，中止讀取
    10:42:16.398  LLM 處理完成: 角色=泰翻, 耗時=10.00s, chunks=0, 停止=True

`chunks=0` 但 `should_stop` 喺 client 層被檢查到 —— 即係**有 bytes 一路流入**，
只係一個 `delta.content` 都冇。原因：服務商用嘅係推理模型
（DeepSeek-V4-Flash / V3.1-Terminus），思考階段淨係送 `delta.reasoning_content`。
舊 parser 只讀 `delta.content`，所以：

  * 思考 10 秒 → 一個 content chunk 都冇 → 撞正 polish_timeout=10s 上限
  * 被當成「keep-alive 心跳、模型冇喺度做嘢」殺死 → 丟棄結果、貼返 ASR 原文

用戶睇落就係「撳咗右 Ctrl，重新潤色冇用新角色，仲係原本嘅文字」。

呢個檔案鎖三件事：
  1. `reasoning_content` 算「有進度」，唔可以當停滯（但唔可以混入輸出）
  2. 逾時語義分兩層：停滯上限（多耐冇輸出）＋ 總時長硬上限
  3. socket read timeout 唔可以直接等於潤色預算（首字延遲 > 預算就必死）
"""

from __future__ import annotations

import json
import os
import sys
import threading

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from llm.client import LLMClient
from utils.config import AppConfig


# ─── 共用小工具 ────────────────────────────────────────────

def _sse(payload: dict) -> bytes:
    return b"data: " + json.dumps(payload).encode("utf-8") + b"\n\n"


def _reasoning(text: str) -> bytes:
    return _sse({"choices": [{"delta": {"reasoning_content": text}}]})


def _content(text: str) -> bytes:
    return _sse({"choices": [{"delta": {"content": text}}]})


class _FakeResponse:
    """假 urllib3 回應：逐塊吐 bytes。"""

    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = list(chunks)
        self.closed = False
        self.released = False

    def stream(self, size: int, decode_content: bool = True):
        yield from self._chunks

    def close(self) -> None:
        self.closed = True

    def release_conn(self) -> None:
        self.released = True


class _FakeClock:
    """可控時鐘：每次讀取推進固定秒數。"""

    def __init__(self, step: float = 0.0) -> None:
        self.now = 1000.0
        self.step = step

    def __call__(self) -> float:
        self.now += self.step
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _app():
    from dataclasses import replace

    from app.app import VoiceApp

    app = object.__new__(VoiceApp)
    cfg = AppConfig()
    app._config = replace(cfg, output=replace(cfg.output, paste_mode=False))
    app._processing_lock = threading.Lock()
    app._is_processing = False
    app._is_repolishing = False
    app._recorder = None
    app._hotword = None
    app._llm = None
    app._target_hwnd = None
    app._last_result = "上一次的結果"
    app._last_pre_llm_text = "上一次的結果"
    app._invoke_gui = lambda *a: None
    app._shutting_down = False
    return app


class _CapturingProcessor:
    def __init__(self) -> None:
        self.kwargs: dict = {}

    def process(self, **kwargs):
        from llm.processor import LLMResult

        self.kwargs = kwargs
        return LLMResult(text="潤色後")


# ─── 第 1 層：reasoning_content 要算「有進度」 ──────────────

def test_parse_sse_line_reports_reasoning_as_progress():
    """思考輸出唔係內容，但係「模型正在做嘢」嘅鐵證。"""
    content, reason, is_done, reasoning = LLMClient._parse_sse_line(
        _reasoning("諗緊點翻譯").strip()
    )

    assert content == "", "reasoning_content 唔可以混入潤色輸出"
    assert is_done is False
    assert reason == ""
    assert reasoning == "諗緊點翻譯", (
        "推理模型思考階段被當成『冇進度』→ 撞 polish_timeout 被殺（實測 10:42 卡死點）"
    )


def test_parse_sse_line_content_is_progress_too():
    content, _reason, is_done, reasoning = LLMClient._parse_sse_line(
        _content("你好").strip()
    )
    assert content == "你好"
    assert is_done is False
    assert reasoning == "", "純內容行唔應該有思考輸出"


def test_parse_sse_line_keepalive_is_not_progress():
    """真心跳（註解行／空 delta）唔可以扮成進度，否則卡死保護報廢。"""
    empty_delta = _sse({"choices": [{"delta": {}}]}).strip()
    for raw in (b": ping", b"", empty_delta):
        content, _r, _d, reasoning = LLMClient._parse_sse_line(raw)
        assert not content and not reasoning, f"{raw!r} 唔應該算進度"


def test_parse_sse_stream_notifies_progress_on_reasoning():
    """client 收到思考 delta 要通知 should_stop 重置停滯計時。"""
    notified: list[int] = []

    class _Stop:
        def notify_progress(self) -> None:
            notified.append(1)

        def __call__(self) -> bool:
            return False

    resp = _FakeResponse([_reasoning("思考中…"), _content("你好"), b"data: [DONE]\n"])
    out = list(LLMClient._parse_sse_stream(resp, {}, _Stop(), None))

    assert out == ["你好"]
    assert len(notified) >= 2, (
        "reasoning + content 都要算進度，否則長思考必定被停滯逾時殺死"
    )


def test_parse_sse_stream_tolerates_plain_callable_should_stop():
    """舊呼叫端傳普通 lambda（冇 notify_progress）唔可以炸。"""
    resp = _FakeResponse([_reasoning("思考"), _content("OK"), b"data: [DONE]\n"])
    out = list(LLMClient._parse_sse_stream(resp, {}, lambda: False, None))
    assert out == ["OK"]


# ─── 第 2 層：PolishDeadline 停滯 vs 總時長 ──────────────────

def test_polish_deadline_stall_resets_on_progress():
    from llm.deadline import PolishDeadline

    clock = _FakeClock()
    d = PolishDeadline(stall_seconds=10.0, total_seconds=600.0, clock=clock)

    clock.advance(9.0)
    assert d() is False
    d.notify_progress()          # 思考 delta 到咗
    clock.advance(9.0)
    assert d() is False, "有進度就唔算停滯 —— 推理模型思考 60 秒都應該畀佢做完"
    clock.advance(11.0)
    assert d() is True
    assert d.reason == "stall"


def test_polish_deadline_total_cap_wins_even_with_progress():
    """服務商無限吐 token 都要有絕對上限，否則又係卡死。"""
    from llm.deadline import PolishDeadline

    clock = _FakeClock()
    d = PolishDeadline(stall_seconds=10.0, total_seconds=30.0, clock=clock)

    for _ in range(20):
        clock.advance(5.0)
        d.notify_progress()
        if d():
            break

    assert d() is True
    assert d.reason == "total"


def test_polish_deadline_is_sticky():
    """一旦逾時就唔可以因為之後有 progress 而『翻生』。"""
    from llm.deadline import PolishDeadline

    clock = _FakeClock()
    d = PolishDeadline(stall_seconds=5.0, total_seconds=600.0, clock=clock)
    clock.advance(6.0)
    assert d() is True
    d.notify_progress()
    assert d() is True


# ─── 第 3 層：呼叫層 —— read timeout 唔等於潤色預算 ──────────

def test_read_timeout_not_capped_by_polish_timeout():
    """polish_timeout=10 唔可以變成 socket read timeout。

    實測：主管線連續 4 次 `Read timed out. (read timeout=10)` —— 推理模型
    首字延遲超過 10 秒就整個請求死，用戶睇到「網路連線失敗」但網路根本冇事。
    """
    app = _app()
    proc = _CapturingProcessor()
    assert app._config.llm.polish_timeout == 10.0

    app._try_llm_polish("測試", llm_processor=proc)

    assert proc.kwargs["request_timeout"] >= app._POLISH_MIN_READ_TIMEOUT, (
        "read timeout 跟住 polish_timeout 收窄 → 首字慢過預算就必定失敗"
    )


def test_should_stop_supports_progress_notification():
    """傳落去嘅 should_stop 一定要係識收進度通知嗰種。"""
    app = _app()
    proc = _CapturingProcessor()

    app._try_llm_polish("測試", llm_processor=proc)

    stop = proc.kwargs["should_stop"]
    assert callable(stop)
    assert callable(getattr(stop, "notify_progress", None)), (
        "普通 lambda 收唔到進度 → 思考階段照樣被殺"
    )


def test_total_budget_is_larger_than_stall_budget():
    """潤色總預算要闊過停滯容忍，否則思考模型永遠做唔完。"""
    app = _app()

    stall = app._polish_stall_for()
    total = app._polish_timeout_for("你好")

    assert stall == 10.0, "停滯容忍應該直接沿用用戶設定"
    assert total >= stall * 3, f"總預算 {total}s 太窄，泰翻類角色實測要 7–9s 以上"
    assert total <= app._POLISH_TIMEOUT_MAX


def test_repolish_gets_same_generous_budget():
    """重新潤色係用戶主動撳、肯等嘅操作，唔可以照抄即時語音嘅緊預算。"""
    app = _app()
    proc = _CapturingProcessor()
    app._build_repolish_processor = lambda: (proc, "custom_role")

    app._run_repolish()

    stop = proc.kwargs["should_stop"]
    assert callable(getattr(stop, "notify_progress", None))
    assert proc.kwargs["request_timeout"] >= app._POLISH_MIN_READ_TIMEOUT


# ─── 端到端：思考 30 秒之後先出內容，唔可以被殺 ──────────────

def test_long_reasoning_then_content_survives(monkeypatch):
    """完整重現 10:42 卡死：思考期比 polish_timeout 長，但仍要成功。"""
    from llm.deadline import PolishDeadline

    clock = _FakeClock()
    deadline = PolishDeadline(stall_seconds=10.0, total_seconds=300.0, clock=clock)

    # 每塊之間隔 3 秒（< 10s 停滯容忍），思考 30 秒後先出內容
    chunks: list[bytes] = [_reasoning(f"思考 {i}") for i in range(10)]
    chunks += [_content("翻譯結果"), b"data: [DONE]\n"]

    class _TickingResponse(_FakeResponse):
        def stream(self, size: int, decode_content: bool = True):
            for c in self._chunks:
                clock.advance(3.0)
                yield c

    out = list(LLMClient._parse_sse_stream(_TickingResponse(chunks), {}, deadline, None))

    assert out == ["翻譯結果"], (
        f"思考 30 秒被殺（reason={deadline.reason}）—— 正是用戶撳右 Ctrl 見到嘅症狀"
    )


def test_silent_stream_still_aborts_on_stall():
    """真卡死（只有心跳、冇任何 delta）必須照殺 —— v3.9.6 修復唔可以退化。"""
    from llm.deadline import PolishDeadline

    clock = _FakeClock()
    deadline = PolishDeadline(stall_seconds=10.0, total_seconds=300.0, clock=clock)

    class _HeartbeatResponse(_FakeResponse):
        def stream(self, size: int, decode_content: bool = True):
            for _ in range(100):
                clock.advance(3.0)
                yield b": keep-alive\n\n"

    meta: dict = {}
    out = list(
        LLMClient._parse_sse_stream(_HeartbeatResponse([]), meta, deadline, None)
    )

    assert out == []
    assert meta.get("stopped") is True
    assert deadline.reason == "stall"


# ─── 慢服務商訊息：唔可以再賴「網路連線失敗」 ────────────────

def test_slow_provider_message_is_actionable():
    """read timeout 唔等於網路壞咗 —— 舊訊息害用戶查極都查唔到根因。"""
    from llm.client import _slow_provider_msg

    msg = _slow_provider_msg(30)

    assert "30" in msg
    assert "網路連線失敗" not in msg
    assert "潤色停滯逾時" in msg, "要指返去改邊個設定"


def test_slow_provider_message_still_triggers_failover():
    """改文案唔可以順手殺埋跨服務商降級。"""
    from llm.client import _slow_provider_msg
    from llm.processor import _FAILOVER_ERROR_MARKERS, LLMProcessor

    assert LLMProcessor._matches(_slow_provider_msg(30), _FAILOVER_ERROR_MARKERS)


# ─── 思考輸出字數：用戶點知「思考模式有冇生效」 ──────────────

def test_reasoning_chars_counted_into_meta():
    """統計思考字數 —— 唔使靠估，用實際收到嘅 reasoning_content 做證。"""
    meta: dict = {}
    resp = _FakeResponse([
        _reasoning("一二三"), _reasoning("四五"), _content("結果"),
        b"data: [DONE]\n",
    ])

    out = list(LLMClient._parse_sse_stream(resp, meta, None, None))

    assert out == ["結果"]
    assert meta["reasoning_chars"] == 5


def test_run_line_shows_thinking_evidence():
    from app.app import VoiceApp
    from llm.processor import LLMResult

    app = object.__new__(VoiceApp)
    app._config = None
    line = app._format_llm_run_line(
        LLMResult(elapsed_time=6.0, used_model="m", reasoning_chars=248),
    )
    assert "思考 248 字" in line, f"冇顯示思考證據：{line}"


def test_run_line_omits_thinking_when_absent():
    """冇思考輸出就唔好顯示 —— 唔可以令非推理模型睇落好似有。"""
    from app.app import VoiceApp
    from llm.processor import LLMResult

    app = object.__new__(VoiceApp)
    app._config = None
    line = app._format_llm_run_line(LLMResult(elapsed_time=1.0, used_model="m"))
    assert "思考" not in line


@pytest.mark.parametrize(("role_id", "response", "invalid"), [
    ("default", "結果格式修正後。", False),
    ("default", "先分析逐字稿同用戶嘅問題。" * 48, True),
    ("default", "<think>先檢查輸入。</think>結果格式修正後。", True),
    ("default", "```python\nprint(42)\n```", True),
    ("default", "~~~python\nprint(42)", True),
    ("default", "以下係潤色後嘅逐字稿：\n結果格式修正後。", True),
    ("default", "我想問下依家輸出格式係咪有問題，請保留 `JSON.parse`。", False),
    ("書面模式", "先分析逐字稿同用戶嘅問題。" * 48, True),
    ("大助理", "```python\nprint(42)\n```", False),
    ("大助理", "以下係回答。" * 70, False),
])
def test_dictation_format_guard_preserves_transcript(monkeypatch, role_id, response, invalid):
    from llm.processor import POLISH_FORMAT_ERROR, LLMProcessor, LLMResult
    from llm.roles import resolve_role

    processor = LLMProcessor(AppConfig())
    monkeypatch.setattr(processor, "_client", object())
    monkeypatch.setattr(processor, "_stream_chat", lambda **_: LLMResult(text=response))
    role = resolve_role(role_id, builtin_overrides={"default": "將逐字稿修正後輸出"})
    original = "我想問一下依家輸出格式係咪有問題"
    result = processor.process(original, role)

    assert result.text == (original if invalid else response)
    assert result.error == (POLISH_FORMAT_ERROR if invalid else "")
