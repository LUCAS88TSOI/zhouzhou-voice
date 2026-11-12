"""
重新潤色透明度：設定唔可以被靜默改寫，實際用咗咩要話畀用戶知。

用戶回報（2026-08-23）：重新潤色實際跑嘅模型同設定頁顯示嘅唔同，而且完全
冇任何提示，做完亦冇顯示耗時。日誌實證：

    11:13:36  重新潤色使用服務商: siliconflow, 模型: deepseek-ai/DeepSeek-V4-Flash
    11:17:51  LLM 處理器配置已更新          ← 用戶開設定頁撳 OK
    11:17:54  重新潤色使用服務商: siliconflow, 模型: deepseek-ai/DeepSeek-V3.1-Terminus

根因：`_on_repolish_provider_index_changed()` 用**主服務商**嘅模型重填「重新
潤色模型」下拉，之後撳 OK 就把錯值寫入 config —— 零提示。

（用戶原本推測「逾時就用返舊模型」唔成立：allow_provider_failover=False，
日誌明寫「未開啟跨服務商降級」。）
"""

from __future__ import annotations

import os
import sys
import threading

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from utils.config import AppConfig, LLMConfig


# ─── 共用 fixture ──────────────────────────────────────────

def _app(**llm_over):
    from dataclasses import replace

    from app.app import VoiceApp

    app = object.__new__(VoiceApp)
    cfg = AppConfig()
    app._config = replace(
        cfg,
        output=replace(cfg.output, paste_mode=False),
        llm=replace(cfg.llm, **llm_over) if llm_over else cfg.llm,
    )
    app._processing_lock = threading.Lock()
    app._is_processing = False
    app._is_repolishing = False
    app._recorder = None
    app._hotword = None
    app._llm = None
    app._target_hwnd = None
    app._last_result = "上一次的結果"
    app._last_pre_llm_text = "上一次的結果"
    app._shutting_down = False
    app._llm_hint_shown = False
    app.gui_calls = []
    aliases = {
        "append_flow_result": "append_result",
        "notify_flow_warning": "notify_warning",
        "set_flow_status": "set_status",
    }
    app._invoke_gui = lambda method, *args: app.gui_calls.append(
        (aliases.get(method, method), [a[1] for a in args])
    )
    return app


class _Processor:
    """假 LLMProcessor：可指定實際回應嘅 provider / model。"""

    def __init__(self, used_provider: str = "", used_model: str = "") -> None:
        self.kwargs: dict = {}
        self._used_provider = used_provider
        self._used_model = used_model

    def process(self, **kwargs):
        from llm.processor import LLMResult

        self.kwargs = kwargs
        return LLMResult(
            text="潤色後",
            elapsed_time=5.83,
            used_provider=self._used_provider,
            used_model=self._used_model,
        )


# ─── W1：設定頁唔可以靜默改寫重新潤色模型 ────────────────────

def test_repolish_model_survives_provider_reselect():
    """重揀返同一個服務商，唔可以把重新潤色模型改成主服務商嘅模型。"""
    from gui.settings_panel import SettingsPanel

    llm = LLMConfig(
        active_provider="siliconflow",
        repolish_provider="siliconflow",
        repolish_model="deepseek-ai/DeepSeek-V4-Flash",
        providers={
            "siliconflow": {
                "name": "SiliconFlow",
                "api_url": "https://api.siliconflow.cn/v1",
                "api_key": "fake-test-api-key",
                "model": "Pro/deepseek-ai/DeepSeek-V3.1-Terminus",
                "model_history": [],
            },
        },
    )

    resolved = SettingsPanel._resolve_repolish_model(llm, "siliconflow")

    assert resolved == "deepseek-ai/DeepSeek-V4-Flash", (
        "重揀同一個服務商就把用戶為重新潤色揀嘅模型蓋成主服務商模型 "
        "→ 撳 OK 之後 config 被靜默改寫（實測 11:17:51）"
    )


def test_repolish_model_falls_back_when_provider_changes():
    """真係換咗第二個服務商，先至用該服務商嘅模型。"""
    from gui.settings_panel import SettingsPanel

    llm = LLMConfig(
        active_provider="siliconflow",
        repolish_provider="siliconflow",
        repolish_model="deepseek-ai/DeepSeek-V4-Flash",
        providers={
            "siliconflow": {"model": "Pro/deepseek-ai/DeepSeek-V3.1-Terminus"},
            "bigmodel": {"model": "glm-4-flash"},
        },
    )

    assert SettingsPanel._resolve_repolish_model(llm, "bigmodel") == "glm-4-flash"


def test_repolish_model_empty_when_provider_unknown():
    from gui.settings_panel import SettingsPanel

    llm = LLMConfig(repolish_provider="", repolish_model="x", providers={})
    assert SettingsPanel._resolve_repolish_model(llm, "nope") == ""


# ─── W2：實際用咗邊個服務商／模型要話畀用戶知 ────────────────

def test_result_carries_used_model():
    """LLMResult 要帶得返實際用咗邊個模型，否則根本無從告知用戶。"""
    from llm.processor import LLMResult

    assert hasattr(LLMResult(), "used_model")


def test_notifies_when_model_differs_from_setting():
    """實際模型同設定唔同 → 一定要彈提示，唔可以靜靜雞換走。"""
    app = _app(
        active_provider="siliconflow",
        repolish_provider="siliconflow",
        repolish_model="deepseek-ai/DeepSeek-V4-Flash",
        providers={"siliconflow": {"name": "SiliconFlow", "model": "x"}},
    )
    proc = _Processor(
        used_provider="siliconflow",
        used_model="deepseek-ai/DeepSeek-V3.1-Terminus",
    )
    app._build_repolish_processor = lambda: (proc, "")

    app._run_repolish()

    warnings = [
        args[0] for method, args in app.gui_calls if method == "notify_warning"
    ]
    assert any("DeepSeek-V3.1-Terminus" in w for w in warnings), (
        f"實際模型同設定唔同但零提示，用戶無從得知。實際通知：{warnings}"
    )


def test_no_noise_when_model_matches_setting():
    """一致嘅時候唔可以每次都彈 —— 提示濫發等於冇提示。"""
    app = _app(
        active_provider="siliconflow",
        repolish_provider="siliconflow",
        repolish_model="deepseek-ai/DeepSeek-V4-Flash",
        providers={"siliconflow": {"name": "SiliconFlow", "model": "x"}},
    )
    proc = _Processor(
        used_provider="siliconflow",
        used_model="deepseek-ai/DeepSeek-V4-Flash",
    )
    app._build_repolish_processor = lambda: (proc, "")

    app._run_repolish()

    warnings = [
        args[0] for method, args in app.gui_calls if method == "notify_warning"
    ]
    assert not warnings, f"設定同實際一致但照彈警告：{warnings}"


def test_repolish_compares_against_repolish_provider_not_active():
    """重新潤色要同 repolish_provider 比，唔係同主服務商比。"""
    app = _app(
        active_provider="bigmodel",
        repolish_provider="siliconflow",
        repolish_model="m1",
        providers={
            "bigmodel": {"name": "BigModel"},
            "siliconflow": {"name": "SiliconFlow"},
        },
    )
    proc = _Processor(used_provider="siliconflow", used_model="m1")
    app._build_repolish_processor = lambda: (proc, "")

    app._run_repolish()

    warnings = [
        args[0] for method, args in app.gui_calls if method == "notify_warning"
    ]
    assert not warnings, (
        f"同主服務商比 → 重新潤色用指定服務商時每次都誤報：{warnings}"
    )


# ─── W3：重新潤色完成後要顯示耗時／模型／角色 ────────────────

def test_repolish_appends_timing_line():
    app = _app(
        repolish_provider="siliconflow",
        repolish_model="deepseek-ai/DeepSeek-V4-Flash",
        providers={"siliconflow": {"name": "SiliconFlow"}},
    )
    proc = _Processor(
        used_provider="siliconflow", used_model="deepseek-ai/DeepSeek-V4-Flash",
    )
    app._build_repolish_processor = lambda: (proc, "")

    app._run_repolish()

    appended = [
        args[0] for method, args in app.gui_calls if method == "append_result"
    ]
    timing = [a for a in appended if "[計時]" in a]
    assert timing, f"重新潤色做完冇任何耗時／模型資訊：{appended}"
    line = timing[0]
    assert "5.8" in line, f"冇顯示耗時：{line}"
    assert "DeepSeek-V4-Flash" in line, f"冇顯示實際模型：{line}"


def test_polish_selection_appends_timing_line(monkeypatch):
    from utils.clipboard import ClipboardManager

    app = _app(
        repolish_provider="siliconflow",
        repolish_model="m9",
        providers={"siliconflow": {"name": "SiliconFlow"}},
    )
    proc = _Processor(used_provider="siliconflow", used_model="m9")
    app._build_repolish_processor = lambda: (proc, "")
    monkeypatch.setattr(ClipboardManager, "capture_selection", staticmethod(lambda: "選取文字"))
    monkeypatch.setattr(ClipboardManager, "paste_text", staticmethod(lambda *a, **k: True))

    app._run_polish_selection()

    appended = [
        args[0] for method, args in app.gui_calls if method == "append_result"
    ]
    assert any("[計時]" in a for a in appended), (
        f"潤色選取文字做完冇耗時資訊：{appended}"
    )


# ─── W4：生成參數一鍵回復預設 ────────────────────────────────

def test_default_llm_params_snapshot_is_complete():
    """一鍵回復要蓋齊所有生成參數，唔可以漏低一兩個。"""
    from gui.settings_panel import SettingsPanel

    defaults = SettingsPanel._default_llm_params()

    expected = {
        "temperature", "max_tokens", "top_p", "frequency_penalty",
        "presence_penalty", "do_sample", "polish_timeout", "min_polish_chars",
    }
    assert expected <= set(defaults), f"漏咗：{expected - set(defaults)}"

    fresh = LLMConfig()
    for key, value in defaults.items():
        assert value == getattr(fresh, key), f"{key} 唔係 LLMConfig 嘅預設值"


def test_default_llm_params_do_not_touch_provider_or_keys():
    """回復生成參數唔可以順手清走 API Key／服務商／角色。"""
    from gui.settings_panel import SettingsPanel

    forbidden = {
        "providers", "active_provider", "active_role", "custom_roles",
        "builtin_overrides", "repolish_provider", "repolish_model",
        "repolish_role", "enabled",
    }
    assert not (forbidden & set(SettingsPanel._default_llm_params()))


def test_timing_line_is_honest_on_failure():
    """失敗都要報返真實耗時 —— 顯示 `LLM 0.0s` 等於呃用戶。"""
    from llm.processor import LLMResult

    class _Failing:
        def process(self, **kwargs):
            return LLMResult(
                text="", elapsed_time=51.25, error="服務商 50 秒內都未開始回應",
                used_provider="siliconflow", used_model="m1",
            )

    app = _app(
        repolish_provider="siliconflow", repolish_model="m1",
        providers={"siliconflow": {"name": "SiliconFlow"}},
    )
    app._build_repolish_processor = lambda: (_Failing(), "")

    app._run_repolish()

    lines = [
        args[0] for method, args in app.gui_calls
        if method == "append_result" and "[計時]" in args[0]
    ]
    assert lines, "失敗路徑完全冇摘要"
    assert "51.2" in lines[0] or "51.3" in lines[0], (
        f"失敗時報咗個假耗時：{lines[0]}"
    )
