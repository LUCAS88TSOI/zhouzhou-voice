"""
重新潤色參數同主服務商一致嗰啲層面（Feature 2, 非 GUI 部分）。

背景：揀咗獨立重新潤色供應商之後，生成參數（temperature／max_tokens／top_p／
penalties／do_sample／thinking_depth／extra_params）而家係沿用主服務商配置
（`_build_repolish_processor` 淨係改 provider/model）。用戶想要重新潤色供應商
可以調節嘅參數集同主服務商一模一樣。
"""
from __future__ import annotations

import os
import sys
from dataclasses import replace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from utils.config import AppConfig, LLMConfig

# 用一個 DEFAULT_PROVIDERS 內真實存在嘅 key，確保 repolish_provider 係有效。
_REPO_KEY = "siliconflow"


def _make_voice_app(config):
    from app.app import VoiceApp

    va = VoiceApp()
    va._config = config
    va._main_window = None
    va._asr_process = None
    return va


def _llm(**overrides):
    """以 LLMConfig() 為基、畀 override 生成一個 config 物件。"""
    return replace(LLMConfig(), **overrides)


# ─── Config 欄位 ───────────────────────────────────────────

def test_repolish_params_defaults_mirror_main():
    cfg = LLMConfig()
    assert cfg.repolish_temperature == 0.3
    assert cfg.repolish_max_tokens == 1024
    assert cfg.repolish_top_p == 1.0
    assert cfg.repolish_frequency_penalty == 0.0
    assert cfg.repolish_presence_penalty == 0.0
    assert cfg.repolish_do_sample is True
    assert cfg.repolish_thinking_depth == ""
    assert cfg.repolish_extra_params_json == ""


def test_repolish_params_carry_values():
    cfg = _llm(
        repolish_temperature=0.7, repolish_max_tokens=2048, repolish_top_p=0.9,
        repolish_frequency_penalty=0.5, repolish_presence_penalty=0.2,
        repolish_do_sample=False, repolish_thinking_depth="high",
        repolish_extra_params_json='{"top_k": 40}',
    )
    assert cfg.repolish_temperature == 0.7
    assert cfg.repolish_max_tokens == 2048
    assert cfg.repolish_thinking_depth == "high"


def test_repolish_params_non_string_guards():
    """手改 config 出咗非字串 → 唔可以炸 LLM init（mirror 主欄位）。"""
    cfg = _llm(repolish_thinking_depth={"x": 1}, repolish_extra_params_json=123)
    assert cfg.repolish_thinking_depth == ""
    assert cfg.repolish_extra_params_json == ""


def test_repolish_numeric_field_guards():
    """repolish_* 數值欄位都要做下限防禦，壞值 fallback 到預設。"""
    cfg = _llm(
        repolish_temperature="abc", repolish_max_tokens=None,
        repolish_top_p="bad", repolish_frequency_penalty=object(),
        repolish_presence_penalty="x", repolish_do_sample="no",
    )
    assert cfg.repolish_temperature == 0.3
    assert cfg.repolish_max_tokens == 1024
    assert cfg.repolish_top_p == 1.0
    assert cfg.repolish_frequency_penalty == 0.0
    assert cfg.repolish_presence_penalty == 0.0
    assert cfg.repolish_do_sample is True


def test_repolish_non_finite_and_unknown_thinking_fall_back():
    """JSON 可表示極端浮點；非有限值與未知思考深度不可流入 API。"""
    cfg = _llm(
        repolish_temperature=float("inf"),
        repolish_top_p=float("nan"),
        repolish_thinking_depth="ultra",
    )
    assert cfg.repolish_temperature == 0.3
    assert cfg.repolish_top_p == 1.0
    assert cfg.repolish_thinking_depth == ""


# ─── _build_repolish_processor 套用 repolish 參數 ──────────

def test_build_repolish_processor_applies_params(monkeypatch):
    """獨立供應商路徑：temp config 要帶 repolish_* 參數。"""
    from llm import processor as proc_mod

    captured: dict = {}

    class _FakeProc:
        def __init__(self, config) -> None:
            captured["config"] = config

        def _is_ready(self):
            return True

    monkeypatch.setattr(proc_mod, "LLMProcessor", _FakeProc)

    cfg = replace(
        AppConfig(),
        llm=_llm(
            repolish_provider=_REPO_KEY, repolish_model="deepseek-ai/DeepSeek-V4-Flash",
            repolish_role="writing",
            repolish_temperature=0.7, repolish_max_tokens=2048, repolish_top_p=0.9,
            repolish_frequency_penalty=0.5, repolish_presence_penalty=0.2,
            repolish_do_sample=False, repolish_thinking_depth="high",
            repolish_extra_params_json='{"top_k": 40}',
        ),
    )
    va = _make_voice_app(cfg)
    proc, role = va._build_repolish_processor()

    llm_cfg = captured["config"]
    assert llm_cfg.active_provider == _REPO_KEY
    assert llm_cfg.enabled is True            # repolish 唔受總開關影響
    # 8 個生成參數必須由 repolish_* 帶入，而非主服務商值
    assert llm_cfg.temperature == 0.7
    assert llm_cfg.max_tokens == 2048
    assert llm_cfg.top_p == 0.9
    assert llm_cfg.frequency_penalty == 0.5
    assert llm_cfg.presence_penalty == 0.2
    assert llm_cfg.do_sample is False
    assert llm_cfg.thinking_depth == "high"
    assert llm_cfg.extra_params_json == '{"top_k": 40}'
    assert role == "writing"


def test_build_repolish_processor_same_as_main_reuses_main(monkeypatch):
    """「與主服務商相同」（repolish_provider 空）→ 沿用主參數／共用 processor。"""
    va = _make_voice_app(replace(AppConfig(), llm=_llm(enabled=True)))
    sentinel = object()
    va._llm = sentinel
    proc, _role = va._build_repolish_processor()
    assert proc is sentinel, "相同服務商應該復用 self._llm（保留連線池／歷史）"


def test_build_repolish_processor_unknown_provider_returns_none(monkeypatch):
    """指定嘅 repolish_provider 唔存在／缺 key → 如實返 None（唔扮成功）。"""
    from llm import processor as proc_mod

    class _NotReady:
        def _is_ready(self):
            return False

    monkeypatch.setattr(proc_mod, "LLMProcessor", lambda config: _NotReady())
    cfg = replace(AppConfig(), llm=_llm(repolish_provider="no-such-provider"))
    va = _make_voice_app(cfg)
    proc, _role = va._build_repolish_processor()
    assert proc is None
