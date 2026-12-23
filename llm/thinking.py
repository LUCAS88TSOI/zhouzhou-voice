"""按服務商及模型翻譯思考深度。未驗證時保留服務端預設，手動 JSON 另行合併。"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

__all__ = ["ThinkingTranslation", "is_openai_luna", "translate_thinking"]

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


def is_openai_luna(provider_key: str, model: str) -> bool:
    return provider_key == "openai" and (model or "").strip().lower() == "gpt-6-luna"


def translate_thinking(provider_key: str, model: str, level: str) -> ThinkingTranslation:
    """只匹配已知型號，避免自訂模型名包含 o1、R1 等片段時誤判。"""
    level = level.strip().lower() if isinstance(level, str) else ""
    if not level or level == "auto":
        return ThinkingTranslation({}, "", False)
    if level not in _LABEL:
        return ThinkingTranslation({}, f"未知思考深度 {level!r}，未送出任何設定。", False)

    name = (model or "").strip().lower()
    params: dict[str, Any] = {}
    note = "未確認此模型支援思考深度，沿用模型預設。"
    if provider_key == "openai":
        luna = is_openai_luna(provider_key, name)
        family = re.fullmatch(r"(gpt-5(?:-mini|-nano)?|o1|o3(?:-mini)?|o4-mini)(?:-\d{4}-\d{2}-\d{2})?", name)
        if luna or family:
            off = "none" if luna else "low" if name.startswith("o") else "minimal"
            params = {"reasoning_effort": off if level == "off" else level}
        else:
            note = f"模型 {model} 未驗證或唔支援思考深度，未送出設定。"
    elif provider_key == "siliconflow":
        if any(marker in name for marker in ("terminus", "think", "reasoner", "r1")):
            note = "模型本身已內建思考，未額外傳送思考開關。"
        elif re.fullmatch(r"(?:pro/)?(?:deepseek-ai/)?deepseek-v(?:3\.1|4(?:-flash|-pro)?)", name):
            params = {"enable_thinking": level != "off"}
            if level != "off":
                params["thinking_budget"] = _BUDGET[level]
        else:
            note = "模型未驗證或唔支援思考深度，未送出設定。"
    elif provider_key == "deepseek":
        note = "沿用所選 DeepSeek 模型的思考設定。"
    if params:
        note = f"{_LABEL[level]} ({params})"
    return ThinkingTranslation(params, note, bool(params))
