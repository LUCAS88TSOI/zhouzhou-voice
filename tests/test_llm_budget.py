"""只使用本機模擬回應，不讀取用戶憑證。"""
import json
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from gui.widgets.llm_inspector import build_summary
from llm.client import LLMClient, _POOL_MANAGER
from llm.processor import LLMProcessor
from llm.provider import ProviderInfo, list_available_providers
from llm.thinking import translate_thinking
from utils.config import AppConfig, LLMConfig


def client(**kwargs):
    return LLMClient(ProviderInfo("custom", "example", "https://example.invalid", "test", "m"), **kwargs)


def response(status, data):
    return SimpleNamespace(status=status, data=json.dumps(data).encode(), release_conn=Mock())


@pytest.mark.parametrize("key", ["custom", "openrouter", "google", "unknown", "openai"])
def test_unverified_model_minimal_payload(key):
    cfg = LLMConfig(thinking_depth="high")
    summary = build_summary(cfg, key, key, "demo-o1-unsupported")
    limit = "max_completion_tokens" if key == "openai" else "max_tokens"
    assert summary.params == {"model": "demo-o1-unsupported", "stream": True, "messages": [], limit: 1024}
    assert not translate_thinking(key, "demo-o1-unsupported", "high").supported


@pytest.mark.parametrize("key", ["openai", "custom"])
def test_cap_survives_manual_overrides_and_retry(key):
    cfg = LLMConfig(
        active_provider=key, output_token_cap=256,
        extra_params_json='{"model":"wrong","messages":[],"stream":false,"max_tokens":8000}',
        providers={key: {"api_url": "https://example.invalid", "api_key": "test", "model": "m"}},
    )
    proc = LLMProcessor(cfg)
    llm = proc._build_client(proc._provider, max_tokens=32768)
    req = llm._build_chat_request([{"role": "user", "content": "test"}], True)
    payload = req.to_payload(exclude=frozenset(req.extra_params))
    assert payload["model"] == "m" and payload["messages"] and payload["stream"]
    limit = "max_completion_tokens" if key == "openai" else "max_tokens"
    assert payload[limit] == build_summary(cfg, key, key, "m").params[limit] == 256


@pytest.mark.parametrize("reason", ["region unsupported", "model not found", "invalid max_tokens"])
def test_no_extra_request_on_unrelated_400(monkeypatch, reason):
    send = Mock(return_value=response(400, {"error": reason}))
    monkeypatch.setattr(_POOL_MANAGER, "urlopen", send)
    assert client(top_p=0.6).chat_sync([]) == ""
    assert send.call_count == 1


def test_only_explicitly_rejected_option_removed_once(monkeypatch):
    send = Mock(side_effect=[response(400, {"error": "unsupported parameter temperature"}),
                             response(400, {"error": "unknown parameter top_p"})])
    monkeypatch.setattr(_POOL_MANAGER, "urlopen", send)
    result, warnings = client(temperature=0.7, top_p=0.8, output_token_cap=128).chat_sync_with_warnings([])
    assert result == "" and len(warnings) == 1 and send.call_count == 2
    a, b = [json.loads(call.kwargs["body"]) for call in send.call_args_list]
    assert a.pop("temperature") == 0.7 and a == b and b["max_tokens"] == 128


def test_no_retry_after_cancel(monkeypatch):
    send = Mock(return_value=response(400, {"error": "unsupported parameter top_p"}))
    monkeypatch.setattr(_POOL_MANAGER, "urlopen", send)
    meta = {}
    gen, _ = client(top_p=0.8).chat_with_warnings([], meta=meta, should_stop=lambda: True)
    assert not list(gen) and meta["stopped"] and send.call_count == 1


@pytest.mark.parametrize("data", [{}, {"choices": [{"message": {"content": " "}}]},
                                  {"choices": [{"message": {"content": "abc"}, "finish_reason": "length"}]}])
def test_connection_needs_complete_reply(monkeypatch, data):
    monkeypatch.setattr(_POOL_MANAGER, "urlopen", Mock(return_value=response(200, data)))
    assert not client().test_connection()[0]


def test_invalid_config_does_not_enable_paid_fallback():
    cfg = LLMConfig(allow_provider_failover="false", max_tokens=None, temperature=float("nan"),
                    providers={"x": {"enabled": "false", "api_url": "x", "api_key": "k"},
                               "y": {"api_url": "y", "api_key": None}})
    assert not cfg.allow_provider_failover and list_available_providers(cfg) == []
    assert cfg.temperature == 0.3 and cfg.max_tokens == 1024


@pytest.fixture
def qt():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def test_budget_and_background_connection(qt, tmp_path, monkeypatch):
    from core.recording_db import RecordingDatabase
    from gui.settings_panel import SettingsPanel

    monkeypatch.setattr(RecordingDatabase, "DB_PATH", tmp_path / "records.db")
    panel = SettingsPanel(AppConfig())
    panel._output_token_cap.setValue(200)
    assert panel.get_config().llm.output_token_cap == panel._preview_repolish_fields().output_token_cap == 200
    panel._api_key_input.setText("test")
    threads = []

    def test_connection(self, timeout):
        threads.append(threading.current_thread())
        return True, "ok", 0.2

    monkeypatch.setattr(LLMClient, "test_connection", test_connection)
    panel._test_btn.click()
    end = time.monotonic() + 2
    while not panel._test_btn.isEnabled() and time.monotonic() < end:
        qt.processEvents()
        time.sleep(0.005)
    assert threads and threads[0] != threading.current_thread()
    assert panel._test_btn.isEnabled() and "ok" in panel._test_result_label.text()
    panel.deleteLater()


def test_benchmark_discloses_hidden_selection(qt):
    from gui.widgets.llm_benchmark_dialog import LlmBenchmarkDialog

    dlg = LlmBenchmarkDialog("custom", "https://example.invalid", "test", ["a", "b"], ["b"])
    assert dlg.selected_models == ["b"]
    dlg._apply_filter("a")
    dlg._set_all(True)
    assert "4 次" in dlg._cost_hint.text() and len(dlg.selected_models) == 2
    dlg.deleteLater()

def test_echoed_payload_not_used_as_retry_evidence(monkeypatch):
    send = Mock(return_value=response(400, {"error": {"message": "region unsupported"},
                                            "request": {"top_p": 0.8}}))
    monkeypatch.setattr(_POOL_MANAGER, "urlopen", send)
    assert client(top_p=0.8).chat_sync([]) == ""
    assert send.call_count == 1


def test_fallback_respects_budget_after_long_recording(monkeypatch):
    from llm.processor import LLMResult

    providers = {key: {"api_url": "https://example.invalid", "api_key": "test", "model": "m"}
                 for key in ("openai", "custom")}
    proc = LLMProcessor(LLMConfig(active_provider="openai", providers=providers,
                                  allow_provider_failover=True, output_token_cap=400))
    captured = []

    def fake_stream(client, **kwargs):
        captured.append(client._build_chat_request([], True).to_payload())
        return LLMResult(text="ok")

    monkeypatch.setattr(proc, "_stream_chat", fake_stream)
    result = proc._failover([], proc._provider, "HTTP 403", None, None, max_tokens=32768)
    assert result.used_provider == "custom" and captured[0]["max_tokens"] == 400
