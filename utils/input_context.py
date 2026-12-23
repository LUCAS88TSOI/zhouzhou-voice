"""以 Windows UI Automation 讀取開錄時已聚焦輸入框嘅有限前文。"""

from __future__ import annotations

import re
from functools import lru_cache

from utils.clipboard import foreground_window
from utils.logger import get_logger

try:
    import comtypes
except ImportError:
    comtypes = None

logger = get_logger("input_context")
_CONTEXT_CHARS = 96
_TERM = re.compile(r"[A-Za-z][A-Za-z0-9_.+#-]{1,31}|[\u3400-\u9fff]+")


def extract_hotwords(before: str, after: str) -> str:
    """優先使用靠近游標嘅短詞，控制 ASR 提示長度。"""
    candidates = [*_TERM.findall(before)[::-1], *_TERM.findall(after)]
    unique: dict[str, str] = {}
    for candidate in candidates:
        term = candidate.strip(".-")
        if 2 <= len(term) <= (28 if term.isascii() else 8):
            unique.setdefault(term.casefold(), term)
    return ",".join(list(unique.values())[:6])


@lru_cache(maxsize=1)
def _automation_module():
    from comtypes.client import GetModule

    return GetModule("UIAutomationCore.dll")


def _read_hotwords() -> str:
    from comtypes.client import CreateObject

    uia = _automation_module()
    client = CreateObject(uia.CUIAutomation8, interface=uia.IUIAutomation2)
    client.ConnectionTimeout = 350
    client.TransactionTimeout = 350
    element = client.GetFocusedElement()
    if not element or element.CurrentIsPassword or not element.CurrentHasKeyboardFocus:
        return ""
    if element.CurrentControlType not in (uia.UIA_EditControlTypeId, uia.UIA_DocumentControlTypeId):
        return ""

    pattern = element.GetCurrentPattern(uia.UIA_TextPatternId)
    if not pattern:
        return ""
    ranges = pattern.QueryInterface(uia.IUIAutomationTextPattern).GetSelection()
    if not ranges or ranges.Length != 1:
        return ""
    caret = ranges.GetElement(0)
    start = uia.TextPatternRangeEndpoint_Start
    end = uia.TextPatternRangeEndpoint_End
    # 只喺有單一游標位置時讀取附近文字。
    if caret.CompareEndpoints(start, caret, end) != 0:
        return ""
    if element.CurrentControlType == uia.UIA_DocumentControlTypeId:
        if caret.GetAttributeValue(uia.UIA_IsReadOnlyAttributeId) is not False:
            return ""

    left = caret.Clone()
    left.MoveEndpointByUnit(start, uia.TextUnit_Character, -_CONTEXT_CHARS)
    right = caret.Clone()
    right.MoveEndpointByUnit(end, uia.TextUnit_Character, _CONTEXT_CHARS)
    before = left.GetText(_CONTEXT_CHARS) or ""
    after = right.GetText(_CONTEXT_CHARS) or ""
    return extract_hotwords(before, after)


def capture_hotwords(expected_window: int) -> str:
    """在背景線程擷取術語。讀取失敗時繼續正常轉錄。"""
    if comtypes is None or not expected_window or foreground_window() != expected_window:
        return ""

    try:
        comtypes.CoInitializeEx(comtypes.COINIT_MULTITHREADED)
        try:
            hotwords = _read_hotwords()
        finally:
            comtypes.CoUninitialize()
    except (comtypes.COMError, OSError, ValueError, AttributeError, TypeError) as exc:
        logger.debug("無法取得目前輸入位置（%s）", type(exc).__name__)
        return ""

    return hotwords if foreground_window() == expected_window else ""
