"""
LLM 請求預覽／發送測試：設定有冇生效，未發送前先睇得到（B+A 方案）。

「預覽」唔會真發請求 —— 只顯示將送出嘅 payload（遮 Key）、每個參數來源
（內建／思考深度 B／額外 A）、預判會被剝走嘅參數。零風險。
"""

from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from gui.widgets.llm_inspector import build_summary, render_summary
from utils.config import LLMConfig


@pytest.fixture
def qapp():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication(sys.argv)


# ─── build_summary：來源標籤 ─────────────────────────────────

def test_summary_sources_attributed():
    """B 送嘅 key 標「思考深度 (B)」；A 送嘅標「額外參數 (A)」。"""
    llm = LLMConfig(
        thinking_depth="high",
        extra_params_json='{"top_k": 40}',
    )
    s = build_summary(llm, "openai", "OpenAI", "gpt-5")

    assert s.sources["reasoning_effort"] == "思考深度 (B)"
    assert s.sources["top_k"] == "額外參數 (A)"
    # B 翻譯層確定 OpenAI 支援 reasoning_effort，唔會預判剝除
    assert "reasoning_effort" not in s.would_strip


def test_summary_would_strip_only_a_and_builtin():
    """剝除預判唔涵蓋 B —— 只針對內建可選＋A 額外參數。"""
    llm = LLMConfig(
        thinking_depth="high",
        extra_params_json='{"top_k": 40}',
        do_sample=True,
    )
    s = build_summary(llm, "openai", "OpenAI", "gpt-5")

    # OpenAI 唔支援 top_k／do_sample → 標剝除
    assert "top_k" in s.would_strip
    assert "do_sample" in s.would_strip


def test_summary_notes_unsupported():
    s = build_summary(
        LLMConfig(extra_params_json='{"top_k": 40}'), "openai", "OpenAI", "gpt-5",
    )
    assert "唔支援" in s.note
    assert "top_k" in s.note


def test_summary_unknown_provider_needs_live_test():
    """未知 provider → 唔敢預判，提示用發送測試實測。"""
    s = build_summary(LLMConfig(), "no-such-provider", "MyCo", "m1")
    assert s.would_strip == set()
    assert "發送測試" in s.note or "實測" in s.note


def test_summary_extra_overrides_builtin_source():
    """A 覆蓋內建 → 來源要標返「額外參數 (A)」，唔可以係內建。"""
    s = build_summary(
        LLMConfig(extra_params_json='{"temperature": 0.9}'),
        "openai", "OpenAI", "gpt-5",
    )
    assert s.params["temperature"] == 0.9
    assert s.sources["temperature"] == "額外參數 (A)"


def test_openai_luna_summary_matches_polish_payload():
    summary = build_summary(
        LLMConfig(thinking_depth="off", top_p=0.9, extra_params_json='{"max_tokens": 180}'),
        "openai", "OpenAI", "gpt-6-luna",
    )
    assert summary.params == {
        "model": "gpt-6-luna",
        "messages": [],
        "stream": True,
        "max_completion_tokens": 180,
        "reasoning_effort": "none",
    }
    assert summary.sources["max_completion_tokens"] == "額外參數 (A)"
    assert not summary.would_strip


# ─── render_summary：人話 ───────────────────────────────────

def test_render_shows_provider_model_and_sources():
    s = build_summary(
        LLMConfig(thinking_depth="high"), "openai", "OpenAI", "gpt-5",
    )
    text = render_summary(s)
    assert "OpenAI" in text
    assert "gpt-5" in text
    assert "思考深度 (B)" in text


def test_render_notes_deepseek_needs_model_choice():
    s = build_summary(LLMConfig(thinking_depth="high"), "deepseek", "DeepSeek", "deepseek-chat")
    assert "reasoner" in s.note or "模型" in s.note


# ─── 發送測試 dialog（callback 注入）─────────────────────────

def test_dialog_send_test_invokes_callback(qapp):
    import time

    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication(sys.argv)
    from gui.widgets.llm_inspector import LLMInspectorDialog

    calls = []

    def send(_should_cancel):
        calls.append(1)
        return {"status": 200, "thinking_chars": 248, "elapsed": 5.8, "warnings": []}

    dlg = LLMInspectorDialog(build_summary(LLMConfig(), "openai", "OpenAI", "gpt-5"), send_test=send)
    dlg._on_send()

    deadline = time.monotonic() + 2.0
    while "248" not in dlg._result_view.toPlainText() and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)

    assert calls == [1]
    assert "248" in dlg._result_view.toPlainText()
    assert "5.8" in dlg._result_view.toPlainText()


def test_dialog_close_cancels_background_send(qapp):
    import threading
    import time

    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication(sys.argv)
    from gui.widgets.llm_inspector import LLMInspectorDialog

    cancelled = threading.Event()

    def send(should_cancel):
        deadline = time.monotonic() + 2.0
        while not should_cancel() and time.monotonic() < deadline:
            time.sleep(0.01)
        cancelled.set()
        return {"status": "已取消", "elapsed": 0.0, "warnings": []}

    dlg = LLMInspectorDialog(
        build_summary(LLMConfig(), "openai", "OpenAI", "gpt-5"), send_test=send,
    )
    dlg._on_send()
    dlg.reject()

    deadline = time.monotonic() + 1.0
    while not cancelled.is_set() and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)

    assert cancelled.is_set()


def test_render_result_formats_warnings():
    from gui.widgets.llm_inspector import _render_result

    text = _render_result(
        {"status": 200, "thinking_chars": 0, "elapsed": 1.0,
         "warnings": ["已自動移除參數 top_k（服務商不支援）"]},
    )
    assert "top_k" in text
    assert "已自動移除" in text
