# 州州語音 - LLM 角色配置
# 匯出所有內建角色與查詢工具函數

from __future__ import annotations

from dataclasses import replace
from typing import Any, Dict, Sequence

from llm.processor import RoleConfig
from llm.roles.default import DEFAULT_ROLE
from llm.roles.dev_mode import DEV_MODE_ROLE
from llm.roles.writing_mode import WRITING_MODE_ROLE
from llm.roles.instruction_mode import INSTRUCTION_MODE_ROLE
from llm.roles.translator import TRANSLATOR_ROLE
from llm.roles.assistant import ASSISTANT_ROLE

# ---------------------------------------------------------------------------
# 內建角色查詢表：角色 ID → RoleConfig
# ---------------------------------------------------------------------------

BUILTIN_ROLES: dict[str, RoleConfig] = {
    "default": DEFAULT_ROLE,
    "書面模式": WRITING_MODE_ROLE,
    "開發模式": DEV_MODE_ROLE,
    "指令模式": INSTRUCTION_MODE_ROLE,
    "高級翻譯": TRANSLATOR_ROLE,
    "大助理": ASSISTANT_ROLE,
}

# 內建角色的原始提示詞快照（供「恢復預設」功能使用）
_BUILTIN_PROMPTS: dict[str, str] = {
    role_id: role.system_prompt
    for role_id, role in BUILTIN_ROLES.items()
}


def get_role(name: str) -> RoleConfig:
    """取得內建角色，未知名稱使用預設角色。"""
    return BUILTIN_ROLES.get(name, DEFAULT_ROLE)


def _builtin(role_id: str, overrides: Dict[str, str] | None) -> RoleConfig:
    role = BUILTIN_ROLES[role_id]
    if overrides and role_id in overrides:
        return replace(role, system_prompt=overrides[role_id])
    return role


def _custom(entry: Dict[str, Any]) -> RoleConfig:
    return RoleConfig(
        name=entry.get("name", entry.get("id", "")), system_prompt=entry.get("system_prompt", ""),
        output_mode=entry.get("output_mode", "typing"), enable_history=entry.get("enable_history", False),
        enable_hotwords=entry.get("enable_hotwords", False),
    )


def get_all_roles(
    custom_roles: Sequence[Dict[str, Any]] | None = None,
    builtin_overrides: Dict[str, str] | None = None,
) -> list[tuple[str, RoleConfig, bool]]:
    """先列內建，再按設定順序列出自訂角色，略過與內建同名的項目。"""
    result = [(key, _builtin(key, builtin_overrides), True) for key in BUILTIN_ROLES]
    for entry in custom_roles or ():
        key = entry.get("id")
        if key and key not in BUILTIN_ROLES:
            result.append((key, _custom(entry), False))
    return result


def resolve_role(
    role_id: str,
    custom_roles: Sequence[Dict[str, Any]] | None = None,
    builtin_overrides: Dict[str, str] | None = None,
) -> RoleConfig:
    """實際請求與介面使用相同的角色解析，找不到時回傳原始預設角色。"""
    if role_id in BUILTIN_ROLES:
        return _builtin(role_id, builtin_overrides)
    return next((_custom(entry) for entry in custom_roles or () if entry.get("id") == role_id), DEFAULT_ROLE)


def get_builtin_prompt(role_id: str) -> str:
    """取得內建角色的原始提示詞（用於「恢復預設」）。"""
    return _BUILTIN_PROMPTS.get(role_id, "")


__all__: list[str] = [
    "ASSISTANT_ROLE",
    "BUILTIN_ROLES",
    "DEFAULT_ROLE",
    "DEV_MODE_ROLE",
    "INSTRUCTION_MODE_ROLE",
    "TRANSLATOR_ROLE",
    "WRITING_MODE_ROLE",
    "get_all_roles",
    "get_builtin_prompt",
    "get_role",
    "resolve_role",
]
