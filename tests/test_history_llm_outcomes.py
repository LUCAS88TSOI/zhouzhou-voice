"""錄音歷史與 LLM 回覆完整性。只用臨時資料庫及模擬回覆。"""
import io
import threading
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PySide6.QtWidgets import QApplication

from app.app import VoiceApp
from core.recording_db import RecordingDatabase
from gui.widgets.history_tab import HistoryTab
from llm.client import LLMClient
from llm.processor import LLMProcessor, LLMResult, LLMResultStatus, RoleConfig
from llm.provider import ProviderInfo
from utils.config import AppConfig, LLMConfig


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setattr(RecordingDatabase, "DB_PATH", tmp_path / "test.db")
    voice = object.__new__(VoiceApp)
    voice._recording_db = RecordingDatabase()
    voice._config = AppConfig()
    voice._llm = Mock()
    voice._hotword = None
    voice._invoke_gui = Mock()
    voice._processing_lock = threading.Lock()
    yield voice
    voice._recording_db.close()


@pytest.mark.parametrize(("reply", "hint"), [
    (LLMResult(text="半截", truncated=True), "截斷"),
    (LLMResult(text="半截", was_stopped=True), "逾時"),
    (LLMResult(text=" ", used_model="m"), "沒有返回正文"),
    (LLMResult(error="HTTP 403"), "403"),
    (LLMResult(error="缺少設定", not_configured=True), "缺少設定"),
])
def test_history_failure_preserves_text_and_unlocks(app, reply, hint):
    db = app._recording_db
    rid = db.insert(bytes(32), 1, asr_text="原文", llm_text="舊結果", role_id="old")
    app._llm.process.return_value = reply
    app._run_history_reprocess(rid, "default")
    record = db.get_by_id(rid)
    assert (record.llm_text, record.role_id) == ("舊結果", "old")
    method, _, (_, message), changed = app._invoke_gui.call_args.args
    assert method == "finish_history_reprocess" and changed == (bool, False)
    assert hint in message and "已貼" not in message
    assert not any(call.args[0] == "set_status" for call in app._invoke_gui.call_args_list)


def test_tab_selection_double_click_and_same_text(app):
    qt = QApplication.instance() or QApplication([])
    db = app._recording_db
    rid = db.insert(bytes(32), 1, asr_text="原文")
    tab = HistoryTab(db)
    tab.refresh_roles([], {}, "default")
    tab._table.selectRow(0)
    requests = []
    tab.reprocess_requested.connect(lambda *args: requests.append(args))
    tab._reprocess_btn.click()
    tab._reprocess_btn.click()
    assert requests == [(rid, "default")]
    assert not tab._reprocess_btn.isEnabled()
    app._llm.process.return_value = LLMResult(text="原文", used_model="actual")
    app._run_history_reprocess(*requests[0])
    method, *args = app._invoke_gui.call_args.args
    assert method == "finish_history_reprocess"
    tab.finish_reprocess(*(value for _, value in args))
    assert tab._reprocess_btn.isEnabled() and not tab._wait_timer.isActive()
    assert "相同" in tab._reprocess_status.text() and "actual" in tab._reprocess_status.text()
    db.insert(bytes(32), 1, asr_text="新一筆")
    tab._refresh_list()
    assert tab._records[tab._table.currentRow()].id == rid
    tab.deleteLater()
    qt.processEvents()


def test_history_disabled_and_explicit_restore(app):
    db = app._recording_db
    rid = db.insert(bytes(32), 1, asr_text="原文", llm_text="舊結果", role_id="old")
    app._config = replace(app._config, llm=replace(app._config.llm, enabled=False))
    app._run_history_reprocess(rid, "default")
    assert db.get_by_id(rid).llm_text == "舊結果"
    app._run_history_reprocess(rid, "")
    restored = db.get_by_id(rid)
    assert not restored.llm_text and not restored.role_id
    app._llm.process.assert_not_called()


def test_history_worker_rejected_or_missing_record(app):
    app._spawn_worker = Mock(return_value=None)
    app._on_history_reprocess(10, "default")
    assert app._invoke_gui.call_args.args[0] == "finish_history_reprocess"
    app._run_history_reprocess(10, "default")
    assert "不存在" in app._invoke_gui.call_args.args[2][1]
    app._llm.process.assert_not_called()


def test_real_worker_queued_slot_unlocks_history(app):
    from PySide6.QtWidgets import QMainWindow

    from gui.main_window import MainWindow

    qt = QApplication.instance() or QApplication([])
    db = app._recording_db
    rid = db.insert(bytes(32), 1, asr_text="原文")
    tab = HistoryTab(db)
    tab.refresh_roles([], {}, "default")
    tab._table.selectRow(0)
    window = MainWindow.__new__(MainWindow)
    QMainWindow.__init__(window)
    window._settings_panel = SimpleNamespace(_tab_history=tab)
    app._main_window = window
    del app._invoke_gui
    app._llm.process.return_value = LLMResult(text="已修正", used_model="actual")
    tab.reprocess_requested.connect(window.reprocess_requested)
    window.reprocess_requested.connect(app._on_history_reprocess)
    app._active_workers = set()
    app._active_workers_lock = threading.Lock()
    app._is_shutting_down = False
    tab._reprocess_btn.click()
    with app._active_workers_lock:
        workers = list(app._active_workers)
    for worker in workers:
        worker.join(2)
    qt.processEvents()
    assert db.get_by_id(rid).llm_text == "已修正"
    assert tab._reprocess_btn.isEnabled()
    assert "actual" in tab._reprocess_status.text()
    assert tab._dirty
    tab.deleteLater()
    window.deleteLater()


def test_skipped_or_failed_record_does_not_claim_polish(app):
    app._save_flow_recording(0, bytes(32), 1, "原文", final_text="原文")
    rec = app._recording_db.get_recent_meta(1)[0]
    assert rec.role_id == rec.llm_text == ""
    assert "未送出" in app._llm_outcome(LLMResultStatus(False, "原文", False), "原文")
    status = app._llm_outcome(LLMResultStatus(True, "原文", True, used_model="actual"), "原文")
    assert "相同" in status and "actual" in status


@pytest.mark.parametrize("reply", [
    LLMResult(text="半截", truncated=True),
    LLMResult(text="半截", was_stopped=True),
    LLMResult(text="  "),
])
def test_failed_fallback_does_not_pollute_history(reply):
    provider = dict(name="A", api_key="test", model="m", api_url="https://example.invalid")
    config = LLMConfig(active_provider="a", allow_provider_failover=True,
                       providers={"a": provider, "b": dict(provider, model="backup")})
    proc = LLMProcessor(config)
    proc._stream_chat = Mock(side_effect=[LLMResult(error="HTTP 403"), replace(reply)])
    result = proc.process("原文", RoleConfig(enable_history=True))
    assert result.text == "原文"
    assert result.error or result.was_stopped or result.truncated
    assert (result.used_provider, result.used_model) == ("b", "backup")
    assert proc._conversation_history == []


@pytest.mark.parametrize("tail", [b'', b'data: {"error":{"message":"bad"}}\n', b'data: {bad}\n'])
def test_partial_stream_is_rejected(monkeypatch, tail):
    import urllib3
    from llm import client

    body = b'data: {"choices":[{"delta":{"content":"part"}}]}\n' + tail
    response = urllib3.HTTPResponse(body=io.BytesIO(body), status=200, preload_content=False)
    monkeypatch.setattr(client._POOL_MANAGER, "urlopen", lambda *a, **kw: response)
    llm = LLMClient(ProviderInfo("a", "A", "https://example.invalid", "test", "m"))
    with pytest.raises(RuntimeError, match="串流"):
        list(llm.chat([]))


@pytest.mark.parametrize("chunked", [False, True])
@pytest.mark.parametrize("end", [b"data: [DONE]", b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}'])
def test_done_without_http_eof_returns_immediately(monkeypatch, end, chunked):
    from llm import client

    release = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            if chunked:
                self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            data = b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n' + end + b'\n\n'
            self.wfile.write(b"%X\r\n%s\r\n" % (len(data), data) if chunked else data)
            self.wfile.flush()
            release.wait(4)

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        worker = threading.Thread(target=server.handle_request, daemon=True)
        worker.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}"
            send = client._POOL_MANAGER.urlopen
            monkeypatch.setattr(client._POOL_MANAGER, "urlopen",
                                lambda method, endpoint, **kw: send(method, url, **kw))
            llm = LLMClient(ProviderInfo("a", "A", "https://example.invalid", "test", "m"), timeout=1)
            assert list(llm.chat([])) == ["ok"]
        finally:
            release.set()
            worker.join(2)
