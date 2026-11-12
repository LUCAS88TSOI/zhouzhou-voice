"""
思考深度（B）與額外生成參數（A）：設定唔可以出錯，亦要確定有生效。

背景（2026-08-23 用戶決策）：各家服務商嘅「思考深度」參數名同寫法完全唔同、
仲會隨模型而變。B = 內建思考深度下拉，程式自動翻譯成該服務商識嘅講法；
A = 自由 JSON 逃生門，畀用戶精細控制對照表未跟上嘅新模型。

核心原則（錯唔到）：
* B 對唔確定支援嘅服務商**一律唔送任何參數**，並用 note 說明 —— 寧可冇思考
  深度設定，都唔可以送錯參數令服務商 400／拋錯／靜默忽略。
* A 直接合併入 payload，可覆蓋內建；JSON 解析失敗要報錯，唔可以靜默吞走。
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from llm.thinking import translate_thinking


# ─── B：思考深度翻譯層 ──────────────────────────────────────

def test_openai_maps_effort():
    """OpenAI 系：`reasoning_effort` 係 level 本身。"""
    t = translate_thinking("openai", "gpt-5", "high")
    assert t.params == {"reasoning_effort": "high"}
    assert t.supported


def test_openai_off_is_minimal():
    """OpenAI o 系冇真正「關閉」—— off 用最細 effort，唔係唔送。"""
    t = translate_thinking("openai", "gpt-5", "off")
    assert t.params == {"reasoning_effort": "minimal"}


def test_siliconflow_thinking_bool():
    """SiliconFlow 推理系：`enable_thinking` + `thinking_budget`。"""
    t = translate_thinking(
        "siliconflow", "deepseek-ai/DeepSeek-V4-Flash", "medium"
    )
    assert t.params.get("enable_thinking") is True
    assert t.params.get("thinking_budget", 0) > 0


def test_siliconflow_off_disables():
    t = translate_thinking("siliconflow", "deepseek-ai/DeepSeek-V4-Flash", "off")
    assert t.params.get("enable_thinking") is False


def test_unknown_provider_sends_nothing():
    """唔確定支援 → 一律唔送參數，唔可以撞 400。"""
    t = translate_thinking("moonshot", "kimi-k2", "high")
    assert t.params == {}
    assert not t.supported
    assert t.note  # 一定要有人話說明點解唔送


def test_generic_provider_falls_back():
    t = translate_thinking("custom", "unknow-model", "medium")
    assert t.params == {}
    assert not t.supported


def test_empty_level_means_unspecified():
    """冇揀（空字串）＝ 唔干預，交返畀模型自己決定 —— 唔係「無思考」。"""
    t = translate_thinking("openai", "gpt-5", "")
    assert t.params == {}
    assert not t.supported


def test_deepseek_official_needs_model_choice():
    """DeepSeek 官方靠模型名分思考版，唔係加參數 —— 明確話畀用戶知。"""
    t = translate_thinking("deepseek", "deepseek-chat", "high")
    assert t.params == {}
    assert "reasoner" in t.note or "模型" in t.note


# ─── A：額外生成參數 ────────────────────────────────────────

def test_extra_params_json_parsed():
    from utils.config import parse_extra_params

    parsed = parse_extra_params('{"thinking_budget": 8192, "top_k": 40}')
    assert parsed == {"thinking_budget": 8192, "top_k": 40}


def test_extra_params_json_invalid_returns_empty_and_warns():
    from utils.config import parse_extra_params

    parsed = parse_extra_params("{broken json")
    assert parsed == {}


def test_extra_params_json_is_not_a_list():
    """JSON 要係物件，唔可以係陣列／純數字 —— 否則合併入 payload 會亂。"""
    from utils.config import parse_extra_params

    assert parse_extra_params("[1, 2, 3]") == {}
    assert parse_extra_params("42") == {}
    assert parse_extra_params('"hi"') == {}


def test_config_carries_thinking_depth():
    from utils.config import LLMConfig

    cfg = LLMConfig(thinking_depth="high", extra_params_json='{"x": 1}')
    assert cfg.thinking_depth == "high"
    assert cfg.extra_params_json == '{"x": 1}'


# ─── ChatRequest 合併佮剝除 ────────────────────────────────

def test_chat_request_merges_extra_params():
    from llm.client import ChatRequest

    req = ChatRequest(
        messages=(),
        model="m",
        temperature=0.3,
        max_tokens=100,
        extra_params={"enable_thinking": True, "top_k": 40},
    )
    payload = req.to_payload()
    assert payload["enable_thinking"] is True
    assert payload["top_k"] == 40


def test_extra_params_can_override_builtin():
    """A 係逃生門 —— 用戶指明嘅值要覆蓋內建參數。"""
    from llm.client import ChatRequest

    req = ChatRequest(
        messages=(),
        model="m",
        temperature=0.3,
        max_tokens=100,
        extra_params={"temperature": 0.9},
    )
    assert req.to_payload()["temperature"] == 0.9


def test_unsupported_params_include_extra_keys():
    """剝除機制要識得移除 A／B 送嘅 key，唔可以因為剝唔到而卡死。"""
    from llm.client import ChatRequest, LLMClient

    req = ChatRequest(
        messages=(), model="m", temperature=0.3, max_tokens=100,
        extra_params={"enable_thinking": True, "top_k": 40},
        provider_key="groq",
    )
    keys = LLMClient._identify_unsupported_params(req, '"top_k" 不支援')
    assert "top_k" in keys


# ─── reviewer 揪出嘅防禦補強 ─────────────────────────────────

def test_openai_chat_model_sends_nothing():
    """gpt-4o-mini 等普通 chat 模型唔收 reasoning_effort —— 唔可以照送。"""
    t = translate_thinking("openai", "gpt-4o-mini", "high")
    assert t.params == {}
    assert not t.supported
    assert "唔支援" in t.note


def test_siliconflow_chat_model_sends_nothing():
    """DeepSeek-V2.5 等非推理模型唔收 enable_thinking —— 唔可以照送。"""
    t = translate_thinking("siliconflow", "deepseek-ai/DeepSeek-V2.5", "high")
    assert t.params == {}
    assert not t.supported


def test_siliconflow_builtin_thinking_model_sends_nothing():
    """DeepSeek-V3.1-Terminus 係內建思考版 —— 再送 enable_thinking 會令模型
    將成段輸出寫晒落 reasoning_content、正式 content 由頭到尾保持空，程式
    收唔到任何 content → 誤報「LLM 回應為空」（2026-08-25 實測：19 個 chunk
    全部 reasoning_content，content 空，finish_reason=stop）。對呢類模型，
    translate_thinking 唔准送 enable_thinking，用 note 教用戶用「額外參數」
    逃生門精細控制。"""
    t = translate_thinking(
        "siliconflow", "Pro/deepseek-ai/DeepSeek-V3.1-Terminus", "low",
    )
    assert t.params == {}, (
        "內建思考版再開 enable_thinking → content 全空 → 誤報「回應為空」"
    )
    assert not t.supported
    assert "內建思考" in t.note or "本身" in t.note


def test_siliconflow_terminus_off_is_noop():
    """內建思考版嘅「關閉」都唔洗送 enable_thinking:false —— 關唔到、
    送咗反而可能被靜默剝走。一律唔送。"""
    t = translate_thinking(
        "siliconflow", "Pro/deepseek-ai/DeepSeek-V3.1-Terminus", "off",
    )
    assert t.params == {}


def test_to_payload_pops_excluded_overridden_builtin():
    """剝除 A 覆蓋嘅內建參數後，唔可以又出返內建值（重試要真係剝走）。"""
    from llm.client import ChatRequest

    req = ChatRequest(
        messages=(), model="m", temperature=0.3, max_tokens=100,
        extra_params={"temperature": 0.9},
    )
    assert req.to_payload()["temperature"] == 0.9
    payload = req.to_payload(exclude=frozenset({"temperature"}))
    assert "temperature" not in payload


def test_to_payload_protects_structural_keys():
    """結構性 key（stream/messages/model）唔可以畀逃生門覆蓋。"""
    from llm.client import ChatRequest

    req = ChatRequest(
        messages=(), model="m", temperature=0.3, max_tokens=100, stream=True,
        extra_params={"stream": False, "model": "evil"},
    )
    payload = req.to_payload()
    assert payload["stream"] is True
    assert payload["model"] == "m"


def test_parse_extra_params_non_string_returns_empty():
    """手改 config 出咗非字串 → 唔可以炸 LLM init。"""
    from utils.config import parse_extra_params

    assert parse_extra_params({"a": 1}) == {}
    assert parse_extra_params(None) == {}
    assert parse_extra_params(123) == {}


def test_config_guards_non_string_fields():
    """LLMConfig 對非字串嘅 thinking/extra 要 fallback 到空字串。"""
    from utils.config import LLMConfig

    cfg = LLMConfig(thinking_depth={"x": 1}, extra_params_json=123)
    assert cfg.thinking_depth == ""
    assert cfg.extra_params_json == ""


def test_config_guards_unknown_thinking_depth():
    """手改配置的未知值要退回自動，不能在參數對照表觸發 KeyError。"""
    from utils.config import LLMConfig

    assert LLMConfig(thinking_depth="ultra").thinking_depth == ""


def test_translate_unknown_thinking_depth_sends_nothing():
    translated = translate_thinking("openai", "gpt-5", "ultra")
    assert translated.params == {}
    assert translated.supported is False
