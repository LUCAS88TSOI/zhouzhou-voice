"""
州州語音 - 思考深度翻譯層

各家服務商嘅「思考深度」參數名同寫法完全唔同：

    OpenAI:      reasoning_effort = minimal / low / medium / high
    SiliconFlow  推理系（DeepSeek/Qwen）: enable_thinking + thinking_budget
    Anthropic:   thinking: {type, budget_tokens}
    DeepSeek 官方: 靠模型名（deepseek-reasoner），唔係加參數

B 策略（錯唔到）—— 對唔確定支援嘅服務商**一律唔送任何參數**，並用 note
說明點解。寧可冇思考深度設定，都唔可以送錯參數令服務商 400／拋錯／靜默
忽略（2026-08-23 用戶決策）。A「額外參數（自由 JSON）」係逃生門，畀用戶
自己精細控制對照表未跟上嘅新模型。

「未指定」（空字串／auto）＝ 唔干預，交返畀模型自己決定 —— 唔係「無思考」。
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

__all__ = ["ThinkingTranslation", "translate_thinking"]

# SiliconFlow 推理系嘅 thinking_budget（level → token）
_BUDGET: dict[str, int] = {"low": 2048, "medium": 4096, "high": 8192}

# 用戶可揀嘅 level → 中文標籤
_LABEL: dict[str, str] = {
    "off": "關閉",
    "low": "低",
    "medium": "中",
    "high": "高",
    "auto": "不指定",
}


@dataclass(frozen=True)
class ThinkingTranslation:
    """翻譯結果。

    params: 要注入 payload 嘅參數（可能為空 = 唔送）。
    note:   人話說明 —— 送咗咩／點解唔送。
    supported: 該 provider/model 是否具備可設定思考（非空 params 才為真）。
    """

    params: dict[str, Any]
    note: str
    supported: bool

    @property
    def summary(self) -> str:
        """inspector / toast 用嘅短句：有嘢送就講送咗咩，冇就講未變更。"""
        if self.params:
            return f"思考深度 → {self.note}"
        return self.note or "思考深度：未變更"


# ─── 規則（provider_key → 翻譯函數）──────────────────────────

def _rule_openai(level: str, model: str) -> dict[str, Any]:
    # OpenAI o 系列用 effort，冇真正「關」—— off 用最細投入
    return {"reasoning_effort": "minimal" if level == "off" else level}


def _rule_siliconflow(level: str, model: str) -> dict[str, Any]:
    # SiliconFlow 上跑 DeepSeek / Qwen 推理版：enable_thinking + thinking_budget
    # 特別防禦（2026-08-25 實測）：SiliconFlow「Thinking 版」模型（模型名含
    # Terminus / think / reasoner / r1）本身已內建思考，再送 enable_thinking
    # 會令模型整段輸出寫晒落 reasoning_content、正式 content 由頭到尾保持空、
    # 最後 finish_reason=stop → 程式收唔到任何 content 誤報「LLM 回應為空」
    # （隔離實測：content_chunks=0、reasoning_chunks=19）。對呢類模型一律唔送
    # enable_thinking，note 教用戶用「額外參數」逃生門精細控制。
    if "terminus" in (model or "").lower() or _is_builtin_thinking(model):
        return {}
    if level == "off":
        return {"enable_thinking": False}
    return {"enable_thinking": True, "thinking_budget": _BUDGET[level]}


_RULES: dict[str, Callable[[str, str], dict[str, Any]]] = {
    "openai": _rule_openai,
    "siliconflow": _rule_siliconflow,
}

# 呢啲服務商**靠模型名**分思考版（DeepSeek 官方 deepseek-reasoner），
# 唔係加參數。改 model 名太 invasive，改為提示、唔送任何參數。
_MODEL_BASED_NOTE: dict[str, str] = {
    "deepseek": (
        "DeepSeek 官方靠揀模型分思考版：要思考請改用 `deepseek-reasoner`，"
        "唔係用參數。"
    ),
}

_DEFAULT_NOTE = (
    "此服務商目前未有對應嘅思考深度參數，未送出任何設定"
    "（可以用「額外參數」自訂）。"
)


def _is_builtin_thinking(model: str) -> bool:
    """模型本身是否已內建思考（唔使 `enable_thinking` 開關）。

    SiliconFlow 上嘅「Thinking 版」模型（模型名含 Terminus / think / reasoner /
    r1）開機就係思考模式，**唔支援、亦唔需要** `enable_thinking` 參數 —— 再送
    呢個參數會令模型把成段輸出寫晒落 `reasoning_content`，正式 `content` 由頭
    到尾保持空、最後 `finish_reason=stop` → 程式收唔到任何 content，誤報
    「LLM 回應為空」（2026-08-25 隔離實測：content_chunks=0 / reasoning_chunks=19）。

    Returns:
        True = 已內建思考，唔應該送 enable_thinking。
    """
    m = (model or "").lower()
    for marker in ("terminus", "think", "reasoner", "r1"):
        if marker in m:
            return True
    return False


def _supports_reasoning(provider_key: str, model: str) -> bool:
    """該 provider 下呢個 model 是否接受思考深度參數。

    保守原則：唔確定就當唔支援 → 唔送（錯唔到）。只對明確嘅推理家族放行，
    否則對 gpt-4o-mini／DeepSeek-V2.5 等普通 chat 模型送 `reasoning_effort`
    會 400／被靜默剝除。只會對 `_RULES` 內嘅 provider 呼叫。
    """
    m = (model or "").lower()
    if provider_key == "openai":
        return any(t in m for t in ("o1", "o3", "o4", "gpt-5"))
    if provider_key == "siliconflow":
        return (
            ("deepseek" in m and any(t in m for t in ("r1", "reasoner", "think", "v3.1", "v4")))
            or ("qwen" in m and "think" in m)
        )
    return True


def translate_thinking(
    provider_key: str,
    model: str,
    level: str,
) -> ThinkingTranslation:
    """把用戶揀嘅思考深度翻譯成該服務商識嘅參數。

    保守原則：provider_key 唔喺對照表 → 唔送任何參數（錯唔到）；就算喺
    對照表，model 唔屬推理家族（例如 gpt-4o-mini）都唔送 —— 同 class 錯誤。
    用 note 說明點解。
    """
    level = (level or "").strip().lower() if isinstance(level, str) else ""
    if not level or level == "auto":
        # 未指定＝唔干預，交返畀模型自己決定（唔係「無思考」）
        return ThinkingTranslation(params={}, note="", supported=False)
    if level not in {"off", "low", "medium", "high"}:
        return ThinkingTranslation(
            params={}, note=f"未知思考深度 {level!r}，未送出任何設定。", supported=False,
        )

    rule = _RULES.get(provider_key)
    if rule is None:
        note = _MODEL_BASED_NOTE.get(provider_key, _DEFAULT_NOTE)
        return ThinkingTranslation(params={}, note=note, supported=False)

    if not _supports_reasoning(provider_key, model):
        return ThinkingTranslation(
            params={},
            note=f"模型 {model} 唔支援思考深度參數，未送出任何設定。",
            supported=False,
        )

    # 內建思考版（Terminus / Think / R1 等）本身已在思考，唔需要「思考深度」參數。
    # 2026-08-25 實測：再送 enable_thinking 會令模型整段輸出寫晒落 reasoning_content、
    # 正式 content 由頭到尾保持空、finish_reason=stop（收唔到任何 content）
    # → 誤報「LLM 回應為空」。此檢查對所有 provider 適用，早退並用 note 說明。
    if _is_builtin_thinking(model):
        return ThinkingTranslation(
            params={},
            note=(
                "模型本身已內建思考（模型名含 Terminus/Think/Reasoner/R1）——"
                "唔需要「思考深度」參數；再送 enable_thinking 會令模型整段輸出"
                "寫入 reasoning_content、正式 content 保持空，誤報「LLM 回應為空」。"
                "可用「額外參數」逃生門精細控制。"
            ),
            supported=False,
        )

    params = rule(level, model)
    label = _LABEL.get(level, level)
    note = f"{label} ({params})"
    return ThinkingTranslation(params=params, note=note, supported=True)
